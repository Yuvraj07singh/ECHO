"""Create, update or remove Echo's AWS deployment (infra/aws/echo.yaml).

One small EC2 server runs the ``deploy`` branch's Docker image behind CloudFront, which provides
HTTPS, WebSockets and edge caching. The server checks the branch every 10 minutes, so publishing
a new build (scripts/build_space.py, then push ``deploy``) updates AWS and Render alike.

Sign in first with ``aws login`` (AWS CLI 2.32 or later; no access keys needed).

    python scripts/deploy_aws.py up         # create the stack, or apply template changes
    python scripts/deploy_aws.py status     # address, server state and health
    python scripts/deploy_aws.py refresh    # pull the deploy branch on the server now
    python scripts/deploy_aws.py logs       # recent bootstrap and server log lines
    python scripts/deploy_aws.py down       # delete everything the stack created (asks first)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "infra" / "aws" / "echo.yaml"
PREFIX_LIST = "com.amazonaws.global.cloudfront.origin-facing"
WINDOWS_CLI = Path.home() / "AppData" / "Local" / "Programs" / "Amazon" / "AWSCLIV2" / "aws.exe"


def cli() -> str:
    found = shutil.which("aws")
    if found:
        return found
    if WINDOWS_CLI.exists():
        return str(WINDOWS_CLI)
    sys.exit("AWS CLI not found: install AWS CLI v2, then run `aws login`.")


def aws(region: str, *args: str, parse: bool = True) -> dict | str:
    """Run one AWS CLI command; JSON output is parsed."""
    cmd = [cli(), *args, "--region", region]
    if parse:
        cmd += ["--output", "json"]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip() or f"aws {' '.join(args[:2])} failed")
    if not parse:
        return done.stdout
    return json.loads(done.stdout) if done.stdout.strip() else {}


def outputs(region: str, stack: str) -> dict[str, str]:
    try:
        found = aws(region, "cloudformation", "describe-stacks", "--stack-name", stack)
    except RuntimeError as exc:
        if "does not exist" in str(exc):
            return {}
        raise
    desc = found["Stacks"][0]
    out = {o["OutputKey"]: o["OutputValue"] for o in desc.get("Outputs", [])}
    out["StackStatus"] = desc["StackStatus"]
    return out


def network(region: str, instance_type: str) -> tuple[str, str]:
    """The default VPC, and its subnet in the first zone that offers *instance_type*."""
    vpcs = aws(region, "ec2", "describe-vpcs", "--filters", "Name=is-default,Values=true")["Vpcs"]
    if not vpcs:
        sys.exit(f"No default VPC in {region}. Create one: aws ec2 create-default-vpc --region {region}")
    vpc = vpcs[0]["VpcId"]
    offers = aws(
        region,
        "ec2",
        "describe-instance-type-offerings",
        "--location-type",
        "availability-zone",
        "--filters",
        f"Name=instance-type,Values={instance_type}",
    )["InstanceTypeOfferings"]
    zones = {o["Location"] for o in offers}
    subnets = aws(
        region,
        "ec2",
        "describe-subnets",
        "--filters",
        f"Name=vpc-id,Values={vpc}",
        "Name=default-for-az,Values=true",
    )["Subnets"]
    usable = sorted((s["AvailabilityZone"], s["SubnetId"]) for s in subnets if s["AvailabilityZone"] in zones)
    if not usable:
        sys.exit(f"No default subnet in {region} offers {instance_type}.")
    return vpc, usable[0][1]


def prefix_list(region: str) -> str:
    found = aws(
        region, "ec2", "describe-managed-prefix-lists", "--filters", f"Name=prefix-list-name,Values={PREFIX_LIST}"
    )["PrefixLists"]
    if not found:
        sys.exit(f"Managed prefix list {PREFIX_LIST} not found in {region}.")
    return found[0]["PrefixListId"]


def health(url: str) -> str:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/health", timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return f"{resp.status} {body.get('status', '')}".strip()
    except Exception as exc:  # report, don't fail
        return f"not answering yet ({exc.__class__.__name__})"


def run_on_server(region: str, instance: str, commands: list[str], wait: int = 900) -> str:
    """Run shell commands on the server through Systems Manager; returns their output."""
    sent = aws(
        region,
        "ssm",
        "send-command",
        "--instance-ids",
        instance,
        "--document-name",
        "AWS-RunShellScript",
        "--comment",
        "Echo",
        "--parameters",
        json.dumps({"commands": commands, "executionTimeout": [str(wait)]}),
    )
    command_id = sent["Command"]["CommandId"]
    deadline = time.monotonic() + wait + 60
    while time.monotonic() < deadline:
        time.sleep(5)
        try:
            got = aws(region, "ssm", "get-command-invocation", "--command-id", command_id, "--instance-id", instance)
        except RuntimeError as exc:
            if "InvocationDoesNotExist" in str(exc):
                continue
            raise
        if got["Status"] not in {"Pending", "InProgress", "Delayed"}:
            text = got.get("StandardOutputContent", "") + got.get("StandardErrorContent", "")
            return f"[{got['Status']}]\n{text.strip()}"
    return "[timed out waiting for the command]"


def up(args: argparse.Namespace) -> int:
    vpc, subnet = network(args.region, args.instance_type)
    params = {
        "InstanceType": args.instance_type,
        "VpcId": vpc,
        "SubnetId": subnet,
        "CloudFrontPrefixListId": prefix_list(args.region),
        "MaxSessions": str(args.max_sessions),
    }
    print(f"Deploying stack {args.stack} to {args.region}: {args.instance_type} in {subnet}")
    print("CloudFront takes 5 to 15 minutes the first time.")
    cmd = [
        cli(),
        "cloudformation",
        "deploy",
        "--region",
        args.region,
        "--stack-name",
        args.stack,
        "--template-file",
        str(TEMPLATE),
        "--capabilities",
        "CAPABILITY_IAM",
        "--no-fail-on-empty-changeset",
        "--tags",
        "project=echo",
        "--parameter-overrides",
        *(f"{k}={v}" for k, v in params.items()),
    ]
    code = subprocess.run(cmd).returncode
    if code != 0:
        print(f"Deploy failed. Events: aws cloudformation describe-stack-events --stack-name {args.stack}")
        return code
    return status(args)


def status(args: argparse.Namespace) -> int:
    out = outputs(args.region, args.stack)
    if not out:
        print(f"No stack {args.stack} in {args.region}.")
        return 1
    for key in ("StackStatus", "SiteUrl", "InstanceId", "PublicIp", "DistributionId"):
        if key in out:
            print(f"{key:15} {out[key]}")
    if "InstanceId" in out:
        state = aws(args.region, "ec2", "describe-instances", "--instance-ids", out["InstanceId"])
        print(f"{'Server':15} {state['Reservations'][0]['Instances'][0]['State']['Name']}")
    if "SiteUrl" in out:
        print(f"{'Health':15} {health(out['SiteUrl'])}")
        print("A new server needs about 5 minutes after the stack finishes to build Echo.")
    return 0


def refresh(args: argparse.Namespace) -> int:
    out = outputs(args.region, args.stack)
    if "InstanceId" not in out:
        sys.exit(f"No stack {args.stack} in {args.region}.")
    cmd = "/opt/echo/update.sh --force" if args.force else "/opt/echo/update.sh"
    print(run_on_server(args.region, out["InstanceId"], [cmd]))
    print(f"Health: {health(out['SiteUrl'])}")
    return 0


def logs(args: argparse.Namespace) -> int:
    out = outputs(args.region, args.stack)
    if "InstanceId" not in out:
        sys.exit(f"No stack {args.stack} in {args.region}.")
    print(
        run_on_server(
            args.region,
            out["InstanceId"],
            [
                "tail -n 25 /var/log/echo-bootstrap.log",
                "journalctl -u echo-update --no-pager -n 25",
                "docker ps --format '{{.Names}} {{.Image}} {{.Status}}'",
                "docker logs --tail 40 echo 2>&1",
                "free -m; df -h /",
            ],
            wait=120,
        )
    )
    return 0


def down(args: argparse.Namespace) -> int:
    if not outputs(args.region, args.stack):
        print(f"No stack {args.stack} in {args.region}.")
        return 0
    if not args.yes:
        answer = input(f"Delete the server, its address and the CloudFront site of stack {args.stack}? Type delete: ")
        if answer.strip() != "delete":
            print("Nothing deleted.")
            return 1
    aws(args.region, "cloudformation", "delete-stack", "--stack-name", args.stack, parse=False)
    print("Deleting (CloudFront takes up to 15 minutes)...")
    subprocess.run(
        [cli(), "cloudformation", "wait", "stack-delete-complete", "--stack-name", args.stack, "--region", args.region]
    )
    print("Deleted." if not outputs(args.region, args.stack) else "Still deleting; check the CloudFormation console.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["up", "status", "refresh", "logs", "down"])
    ap.add_argument("--region", default="ap-south-1", help="default: ap-south-1 (Mumbai)")
    ap.add_argument("--stack", default="echo-sign")
    ap.add_argument("--instance-type", default="t4g.small")
    ap.add_argument("--max-sessions", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="refresh: rebuild even if the branch is unchanged")
    ap.add_argument("--yes", action="store_true", help="down: don't ask")
    args = ap.parse_args()
    try:
        return {"up": up, "status": status, "refresh": refresh, "logs": logs, "down": down}[args.action](args)
    except RuntimeError as exc:
        print(f"AWS error: {exc}", file=sys.stderr)
        if "credentials" in str(exc).lower() or "expired" in str(exc).lower():
            print("Sign in again with: aws login", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

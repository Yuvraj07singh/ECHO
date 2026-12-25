"""The AWS template (infra/aws/echo.yaml) keeps the server private and visitor addresses honest."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

TEMPLATE = Path(__file__).resolve().parents[1] / "infra" / "aws" / "echo.yaml"
PARAMS = {"MaxSessions": "4", "RepoUrl": "https://github.com/Yuvraj07singh/ECHO.git", "Branch": "deploy"}


class _Loader(yaml.SafeLoader):
    """Reads CloudFormation's short tags (!Ref, !Sub, ...) as their long forms."""


def _tag(loader: yaml.SafeLoader, suffix: str, node: yaml.Node):
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    return {suffix if suffix in ("Ref", "Condition") else f"Fn::{suffix}": value}


_Loader.add_multi_constructor("!", _tag)


@pytest.fixture(scope="module")
def stack() -> dict:
    return yaml.load(TEMPLATE.read_text(encoding="utf-8"), Loader=_Loader)  # noqa: S506 - SafeLoader subclass


@pytest.fixture(scope="module")
def user_data(stack: dict) -> str:
    data = stack["Resources"]["LaunchTemplate"]["Properties"]["LaunchTemplateData"]
    sub = data["UserData"]["Fn::Base64"]["Fn::Sub"]
    # CloudFormation fills every ${Name}; the shell code must not use that form itself.
    assert set(re.findall(r"\$\{([^}]*)\}", sub)) <= set(PARAMS)
    return re.sub(r"\$\{(\w+)\}", lambda m: PARAMS[m.group(1)], sub)


def _bash() -> str | None:
    """A real bash: on Windows, Git's, not the WSL launcher in System32."""
    git = shutil.which("git")
    candidates = [shutil.which("bash"), str(Path(git).parents[1] / "bin" / "bash.exe") if git else None]
    for path in candidates:
        if path and Path(path).exists() and "system32" not in path.lower() and "windowsapps" not in path.lower():
            return path
    return None


BASH = _bash()


def _heredoc(script: str, marker: str) -> str:
    match = re.search(rf"<<'{marker}'\n(.*?)\n{marker}\n", script, re.S)
    assert match, f"no <<'{marker}' block"
    return match.group(1)


def test_server_accepts_cloudfront_only(stack: dict):
    rules = stack["Resources"]["SecurityGroup"]["Properties"]["SecurityGroupIngress"]
    assert len(rules) == 1
    (rule,) = rules
    assert (rule["FromPort"], rule["ToPort"]) == (80, 80)
    assert rule["SourcePrefixListId"] == {"Ref": "CloudFrontPrefixListId"}
    assert "CidrIp" not in rule and "CidrIpv6" not in rule


def test_server_hardening(stack: dict):
    data = stack["Resources"]["LaunchTemplate"]["Properties"]["LaunchTemplateData"]
    assert data["MetadataOptions"]["HttpTokens"] == "required"
    assert data["MetadataOptions"]["HttpPutResponseHopLimit"] == 1
    assert data["CreditSpecification"] == {"CpuCredits": "standard"}  # no surplus-credit charges
    assert all(d["Ebs"]["Encrypted"] for d in data["BlockDeviceMappings"])
    assert "KeyName" not in data  # no SSH key: managed through Systems Manager


def test_https_everywhere(stack: dict):
    config = stack["Resources"]["Distribution"]["Properties"]["DistributionConfig"]
    behaviours = [config["DefaultCacheBehavior"], *config.get("CacheBehaviors", [])]
    assert all(b["ViewerProtocolPolicy"] == "redirect-to-https" for b in behaviours)


def test_visitor_address_comes_from_cloudfront(user_data: str):
    env = dict(line.split("=", 1) for line in _heredoc(user_data, "ENV").splitlines())
    # CloudFront appends the visitor's address to X-Forwarded-For; a CF-Connecting-IP header
    # would come straight from the visitor, so it must not be trusted here.
    assert env["ECHO_PROXY_HOPS"] == "1"
    assert env["ECHO_CLIENT_IP_HEADER"] == ""
    assert env["ECHO_MAX_SESSIONS"] == "4"


@pytest.mark.skipif(BASH is None, reason="needs bash")
@pytest.mark.parametrize("part", ["bootstrap", "update.sh"])
def test_scripts_are_valid_shell(user_data: str, part: str):
    script = user_data if part == "bootstrap" else _heredoc(user_data, "SH")
    done = subprocess.run([BASH, "-n"], input=script, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr

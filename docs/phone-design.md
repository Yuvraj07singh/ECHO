# Echo on phones

Echo is designed separately for each kind of screen rather than scaled down from the laptop
version. This note records what changes on a phone and why.

## Who uses Echo on a phone

| Situation | Who holds the phone | What they need |
|---|---|---|
| A quick exchange at a counter, a pharmacy or a bus stop | The signer, camera facing them | Talk on one screen; large captions of the reply |
| The hearing person starts the conversation | The hearing person, back camera on the signer | Switch camera; an unmirrored picture |
| Practising signs | The signer | The dictionary as a list, with the player one tap away |
| A first look, often from a shared link | A recruiter, a teacher, a curious visitor | A short landing page with one clear action |

Two consequences shape everything else: the phone is often held in one hand, and the
conversation must never be hidden behind controls.

## Breakpoints

| Width | Layout |
|---|---|
| Over 900px | Laptop and desktop: top navigation, side-by-side panels |
| 761–900px | Tablet: the laptop layout stacked; the landing page gains a menu button |
| 760px and below | Phone: the app shell described here |
| Phone on its side (500px tall or less) | Camera and conversation side by side |

The phone breakpoint is the same in CSS and JavaScript (`max-width: 760px`).

## Laptop and phone, surface by surface

| Surface | Laptop | Phone |
|---|---|---|
| Navigation | Links in the top bar | Bottom bar with icons (Talk, Translate, Signs, More); "More" opens a sheet |
| Top bar | Logo, links, sign language, connection status | One 56px row: logo, page title, sign language, a connection dot, page actions |
| Talk | Camera and conversation side by side | One screen, no page scroll: camera on top (as tall as the conversation can spare), one row of tools, conversation below with the reply box always just above the navigation bar; speech options in a sheet |
| Translate | Camera with a side panel of results | Camera first, then one row of tools, the running transcript, then result cards; target language inside the translation card |
| Sign dictionary | Grid of signs beside a sticky player | Two-column list with sticky search; the player opens as a sheet; signs load in pages |
| Status | Three figures per row | Two figures per row |
| Dialogs | Centred | Bottom sheets with a drag handle |
| Landing page | Editorial layout, large type | Menu button and full-screen menu; headlines at about half size; numbers as compact rows and a 2 × 2 grid; steps and features as swipeable cards; language cards side by side |
| About | Long page with links in the top bar | Section bar under the top bar that follows the reader |

## Camera screens

- **Tools** are one row of equal buttons, an icon over a one-word label ("Stop", "Flip", "Check",
  "Spell", "Phrases", "Teach"); the full name stays for screen readers. The row never scrolls
  sideways and never runs past the screen.
- **Over the camera** only what the signer needs: live, hands, and on Translate the tracking speed.
  Which tracker runs is shown only while it loads or if it fails.
- **The picture** of a portrait camera in a box wider than it keeps more of the bottom, where the
  hands sign (`object-position: 50% 62%`); the hand overlay follows the same crop.
- **Speed.** Tracking runs in two background threads on phones (see
  [architecture](architecture.md)), so the drawn hand keeps up with the real one.

## Type scale

| Role | Laptop | Phone |
|---|---|---|
| Landing headline | up to 152px | 48–60px |
| Section headline | up to 80px | 30–36px |
| App page title | 34–60px | 26px |
| Top bar title | not shown | 20px |
| Body | 16–17px | 15.5–16.5px |
| Conversation captions | 25px (default size) | 21px (default size); the reader can enlarge them |

Captions stay large on purpose: they are what a hearing person reads at arm's length.

## Phone-only capabilities

- **Back camera.** Talk offers "Switch camera" on devices with more than one camera. The picture
  and the hand overlay are mirrored only for the front camera.
- **Screen stays awake** while the camera runs, using the Screen Wake Lock API, and again after
  the page returns from the background.
- **Install.** "Install Echo" in the More sheet uses the browser's install prompt, or explains
  Add to Home Screen on iOS. The installed app opens full screen and respects the notch and the
  home indicator (safe-area insets).

## Touch and accessibility

- Touch targets are at least 44px; footer and citation links get invisible padding to reach it.
- Text inputs are 16px, so iOS does not zoom in when they gain focus.
- Sheets are modal dialogs only on a phone: focus moves into them, stays inside them, and returns
  to the button that opened them; Escape and a tap outside close them.
- Animations respect `prefers-reduced-motion`.

## Performance

- No live background blur on phones: blur behind a bar is redrawn on every scroll step and camera
  frame.
- The sign dictionary renders 160 signs at a time instead of 2,930.
- The dictionary's player stops drawing while its sheet is closed.

## Implementation

| File | Role |
|---|---|
| `web/js/shell.js` | Builds the bottom navigation, the More sheet, the landing-page menu and the page title; provides sheets (`data-sheet-open`, `data-sheet-close`, `data-sheet-inline`) and moves marked elements on phones (`data-phone-move`) |
| `web/css/mobile.css` | All phone and tablet rules, loaded after `styles.css`; `.phone-only` elements are hidden on larger screens |

Rules that depend on elements created by `shell.js` are scoped to `html.shell`, so a page still
works if that script fails to load.

## Testing

Check every change at 390 × 844 (a current iPhone), 360 × 800 (a common Android phone),
375 × 667 (iPhone SE) and 844 × 390 (a phone on its side), plus a laptop width to confirm nothing
changed there. Chrome's device toolbar emulates all of these.

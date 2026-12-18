// node scripts/record-demo.mjs <articles.js> <article-id> <toneless-lines> <toned-lines> <toneless.mp4> <toned.mp4>
//
// Records the Pelican page in two takes from one taigi-typing article, each
// screencast encoded as its own mp4:
//   1. toneless romanization run together, no spaces or hyphens, typed on a
//      plain keyboard, so the page has to find the word breaks itself;
//   2. the field cleared, TaigiKeyboard's browser extension switched on, and
//      toned romanization typed through it: each word's keys
//      with tone numbers, then the candidate spelled as the article spells it.
// The takes are separate texts because the page reads unmarked syllables as
// tone 1 or 4 once a text carries tone marks.
//
// <articles.js> is taigikeyboard's corpus/taigi-typing/articles.js; the line
// lists are line numbers of the article's tailo, comma separated; an empty
// list ("") skips that take, and its mp4 may be left out. Prints each
// take's typed text, the page's output and the article's Hanji for the same
// lines, so the output can be checked against the original.
//
// Environment:
//   TAIGI_EXTENSION   the staged extension (taigikeyboard: `make -C web extension`
//                     writes web/target/extension); default ../taigikeyboard/web/target/extension
//   EXTENSION_BROWSER a Chromium executable, when Playwright's own is not installed
//   PELICAN_URL       the page; default https://taigikeyboard.tw/pelican/
//
// Needs ffmpeg and `npm install` (playwright-core).
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { chromium } from "playwright-core";

const [, , source, id, tonelessPicks, tonedPicks, tonelessOut, tonedOut] = process.argv;
if (tonedPicks === undefined || (tonelessPicks && !tonelessOut) || (tonedPicks && !tonedOut)) {
  console.error("usage: node scripts/record-demo.mjs <articles.js> <article-id> <toneless-lines> <toned-lines> [toneless.mp4] [toned.mp4]");
  process.exit(1);
}
const url = process.env.PELICAN_URL ?? "https://taigikeyboard.tw/pelican/";
const extensionSource = resolve(process.env.TAIGI_EXTENSION ?? "../taigikeyboard/web/target/extension");

const articles = new Function(`${readFileSync(source, "utf8").replace(/export\s.*$/gms, "")}\nreturn articles;`)();
const article = articles.find((a) => a.id === Number(id));
if (!article?.tailo) {
  console.error(`record-demo: article ${id} in ${source} has no line-aligned tailo; pick one of type "mapped"`);
  process.exit(1);
}
const pickLines = (text, picks) => (picks ? picks.split(",").map((i) => text.split("\n")[Number(i)]) : []);
const toneless = (text) => text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[ -]/g, "");
const tonelessLines = pickLines(article.tailo, tonelessPicks).map(toneless);
const tonedLines = pickLines(article.tailo, tonedPicks).map((line) => line.normalize("NFC"));

// TaigiKeyboard keys for a toned TL word: each syllable's tone mark becomes its
// number after the syllable; tones 1 and 4 carry no mark and get no number.
const TONE_NUMBERS = { "\u0301": "2", "\u0300": "3", "\u0302": "5", "\u0304": "7", "\u030d": "8" };
const keysFor = (word) =>
  word
    .normalize("NFD")
    .split("-")
    .map((syllable) => {
      const tone = [...syllable].map((c) => TONE_NUMBERS[c]).find(Boolean) ?? "";
      return syllable.replace(/[\u0300-\u036f]/g, "") + tone;
    })
    .join("");
// Spaces and hyphens only separate syllables, for the page and for this check.
const squash = (text) => text.normalize("NFC").replace(/[\s-]/g, "");

// The extension, allowed on the page's site: its own question about a site is a
// browser dialog no script can answer.
const extension = mkdtempSync(join(tmpdir(), "record-demo-extension-"));
cpSync(extensionSource, extension, { recursive: true });
const manifest = JSON.parse(readFileSync(join(extension, "manifest.json"), "utf8"));
manifest.host_permissions = [`*://${new URL(url).host}/*`];
writeFileSync(join(extension, "manifest.json"), JSON.stringify(manifest));

const profile = mkdtempSync(join(tmpdir(), "record-demo-profile-"));
const context = await chromium.launchPersistentContext(profile, {
  channel: "chromium",
  executablePath: process.env.EXTENSION_BROWSER || undefined,
  viewport: { width: 1000, height: 760 },
  deviceScaleFactor: 2,
  args: [`--disable-extensions-except=${extension}`, `--load-extension=${extension}`],
});
const worker = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker"));
// Candidates in romanization only, so a commit puts toned TL in the field.
await worker.evaluate(
  (values) => chrome.storage.sync.set({ "taigi.settings": JSON.stringify({ revision: 1, values }) }),
  { candidateDisplayMode: "romanOnly" },
);

const page = context.pages()[0] ?? (await context.newPage());
page.on("pageerror", (e) => console.log("page error", e.message));
const cdp = await context.newCDPSession(page);
let frameDir;
let frames;
const frameName = (i) => `${String(i + 1).padStart(5, "0")}.jpg`;
cdp.on("Page.screencastFrame", ({ data, metadata, sessionId }) => {
  writeFileSync(join(frameDir, frameName(frames.length)), Buffer.from(data, "base64"));
  frames.push(metadata.timestamp);
  cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
});
const startTake = async () => {
  frameDir = mkdtempSync(join(tmpdir(), "record-demo-frames-"));
  frames = [];
  await cdp.send("Page.startScreencast", { format: "jpeg", quality: 92, maxWidth: 2000, maxHeight: 1520 });
};
// Stops the screencast and encodes it; each frame lasts until the next one
// arrived, so the video keeps real time.
const finishTake = async (out) => {
  const end = Date.now() / 1000;
  await cdp.send("Page.stopScreencast");
  const list = frames.map((t, i) => `file '${frameName(i)}'\nduration ${Math.max(0.001, (frames[i + 1] ?? Math.max(end, t + 0.1)) - t).toFixed(4)}`);
  writeFileSync(join(frameDir, "list.txt"), `${list.join("\n")}\nfile '${frameName(frames.length - 1)}'\n`);
  execFileSync("ffmpeg", [
    "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", join(frameDir, "list.txt"),
    "-vf", "fps=30,scale=2000:1520:force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
    "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart", out,
  ], { stdio: "inherit" });
  rmSync(frameDir, { recursive: true, force: true });
};

const box = page.locator("#input");
const pause = (ms) => page.waitForTimeout(ms);
const answered = async () => {
  await pause(200);
  await page.waitForFunction(() => !document.querySelector("#words").ariaBusy, null, { polling: 20, timeout: 60000 });
};
// The take's last answer held a moment, then the result brought to the middle.
const holdResult = async () => {
  await pause(2500);
  await page.locator("#words").evaluate((e) => e.scrollIntoView({ behavior: "smooth", block: "center" }));
  await pause(3500);
};
const shown = () =>
  page.evaluate(() =>
    [...document.querySelector("#words").childNodes].map((n) => (n.nodeName === "RUBY" ? n.firstChild.textContent : n.textContent)).join(""),
  );
// One key at a person's pace: mostly 70 to 150 ms apart, uneven as real typing
// is, with now and then a short hesitation.
const typeKeys = async (keys) => {
  for (const key of keys) {
    await page.keyboard.type(key);
    await pause(70 + Math.random() * 80 + (Math.random() < 0.12 ? 120 + Math.random() * 180 : 0));
  }
};
const clear = async () => {
  await box.click();
  await page.keyboard.press("ControlOrMeta+A");
  await page.keyboard.press("Backspace");
};
const report = (title, typed, output, picks) => `== ${title}\n${typed}\n\n${output}\n\n${pickLines(article.hanji, picks).join("\n")}\n`;

// Take 1: toneless and unbroken, on the plain keyboard.
const recordToneless = async () => {
  await startTake();
  await pause(1000);
  for (const [index, line] of tonelessLines.entries()) {
    if (index > 0) {
      await page.keyboard.press("Enter");
      await pause(450);
    }
    await typeKeys(line);
  }
  await answered();
  const output = await shown();
  await holdResult();
  await finishTake(tonelessOut);
  console.log(report("toneless, unbroken", tonelessLines.join("\n"), output, tonelessPicks));
};

// Take 2: the extension switched on for this tab, as its toolbar popup does.
const recordToned = async () => {
  await startTake();
  await pause(1000);
  const tabId = await worker.evaluate(async () => (await chrome.tabs.query({ active: true }))[0].id);
  const popup = await context.newPage();
  await popup.goto(`chrome-extension://${new URL(worker.url()).host}/popup.html?tab=${tabId}`);
  await popup.locator("#status:not(:empty)").waitFor();
  await popup.locator("#turn-on").click().catch(() => {}); // the popup closes itself once answered
  await page.bringToFront();
  await box.click();
  await page.locator("taigi-keyboard #chip[data-state=taigi]").waitFor({ state: "attached", timeout: 30000 });
  await pause(1200);
  for (const [index, line] of tonedLines.entries()) {
    if (index > 0) {
      await page.keyboard.press("Enter");
      await pause(450);
    }
    for (const [position, word] of line.split(" ").entries()) {
      if (position > 0) {
        await page.keyboard.press("Space");
        await pause(180);
      }
      await typeKeys(keysFor(word));
      await pause(600);
      const listed = await page.locator("taigi-keyboard #candidates li").allTextContents();
      const match = listed.find((text) => squash(text.slice(1)) === squash(word));
      if (!match) {
        throw new Error(`record-demo: no candidate for "${word}" (keys ${keysFor(word)}); listed ${JSON.stringify(listed)}`);
      }
      await page.keyboard.press(match === listed[0] ? "Enter" : match[0]);
      await pause(300);
    }
  }
  const typed = await box.inputValue();
  if (squash(typed) !== squash(tonedLines.join(""))) {
    throw new Error(`record-demo: the field holds ${JSON.stringify(typed)}, not the article's lines`);
  }
  await answered();
  const output = await shown();
  await holdResult();
  await finishTake(tonedOut);
  console.log(report("toned, through TaigiKeyboard", typed, output, tonedPicks));
};

await page.goto(url);
await page.waitForFunction(() => document.querySelector("#status").hidden && !document.querySelector("#words").ariaBusy, null, { timeout: 120000 });
await box.evaluate((e) => { e.rows = 6; });
for (const [lines, record] of [[tonelessLines, recordToneless], [tonedLines, recordToned]]) {
  if (lines.length === 0) continue;
  await page.evaluate(() => window.scrollTo(0, 0));
  await clear();
  await pause(400);
  await record();
}
await context.close();
for (const directory of [profile, extension]) rmSync(directory, { recursive: true, force: true });
console.log(`wrote ${[tonelessPicks && tonelessOut, tonedPicks && tonedOut].filter(Boolean).join(" and ")}`);

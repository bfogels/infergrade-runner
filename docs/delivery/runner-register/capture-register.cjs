// Runs the redesign's nine-state fixture (../runner-redesign/capture-after.cjs) against a dev server in
// light and dark, with an axe check on every state and page. The fixture's output folder, port, axe path
// and theme are swapped in memory, so the redesign's own evidence is never overwritten.
//
// usage: node capture-register.cjs <playwright module> <output folder> <axe.min.js> <port> [receipts.json]
//   npm --prefix apps/desktop-runner run dev -- --port <port> --strictPort   (in another shell)
const fs = require("fs");
const path = require("path");
const [, , playwrightModule, out, axe, port, receipts] = process.argv;
const { chromium } = require(playwrightModule);
const fixture = path.join(__dirname, "..", "runner-redesign", "capture-after.cjs");
const TAGS = ["wcag2a", "wcag2aa", "wcag21aa"];

(async () => {
  const browser = await chromium.launch();
  const report = { viewport: "1000x700", axe_tags: TAGS, themes: {} };
  for (const theme of ["light", "dark"]) {
    let source = fs.readFileSync(fixture, "utf8");
    const swap = (from, to) => {
      if (!source.includes(from)) throw new Error("The fixture changed; update this wrapper: " + from);
      source = source.split(from).join(to);
    };
    fs.mkdirSync(path.join(out, theme), { recursive: true });
    swap("const out='/Users/brianfogelson/Desktop/Code/infergrade/docs/delivery/runner-redesign';", "const out=" + JSON.stringify(path.join(out, theme)) + ";");
    swap("/tmp/runner-redesign-a11y/node_modules/axe-core/axe.min.js", axe);
    swap("http://127.0.0.1:1420/", "http://127.0.0.1:" + port + "/");
    swap("localStorage.setItem('infergrade.runner.theme','light');", "localStorage.setItem('infergrade.runner.theme','" + theme + "');");
    const run = eval("(" + source + ")");
    const page = await browser.newPage({ deviceScaleFactor: 1 });
    const result = await run(page);
    const pages = {};
    for (const name of ["Home", "Models", "Activity", "Settings"]) {
      await page.getByRole("button", { name, exact: true }).click();
      await page.waitForTimeout(150);
      const check = await page.evaluate((tags) => axe.run(document, { runOnly: { type: "tag", values: tags } }), TAGS);
      pages[name] = {
        violations: check.violations.map((v) => ({ id: v.id, nodes: v.nodes.map((n) => n.target) })),
        scroll_width: await page.evaluate(() => document.documentElement.scrollWidth),
        fonts_loaded: await page.evaluate(() => [...new Set([...document.fonts].filter((f) => f.status === "loaded").map((f) => f.family.replace(/["']/g, "")))].sort()),
      };
      await page.screenshot({ path: path.join(out, theme, "page-" + name.toLowerCase() + ".png") });
    }
    report.themes[theme] = { console_errors: result.errors, home_states: result.scenarios, pages };
    await page.close();
  }
  report.axe_version = require(path.join(path.dirname(axe), "package.json")).version;
  await browser.close();
  const text = JSON.stringify(report, null, 2) + "\n";
  if (receipts) fs.writeFileSync(receipts, text);
  else process.stdout.write(text);
})().catch((error) => {
  console.error(error);
  process.exit(1);
});

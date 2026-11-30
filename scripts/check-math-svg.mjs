// Build-time guard for MathJax SVG attribute casing. Runs after
// `vitepress build` (see package.json docs:build) and fails if a page still
// contains a lowercase viewBox on <svg>.
import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";

const distDir = process.argv[2] ?? ".vitepress/dist";
const SVG_LOWERCASE_ATTR_RE = /<svg\b[^>]*\sviewbox=/g;

function walkHtmlFiles(dir, out = []) {
  for (const entry of readdirSync(dir)) {
    const full = path.join(dir, entry);
    const stat = statSync(full);
    if (stat.isDirectory()) {
      walkHtmlFiles(full, out);
    } else if (entry.endsWith(".html")) {
      out.push(full);
    }
  }
  return out;
}

const offenders = [];

for (const page of walkHtmlFiles(distDir)) {
  const count = (readFileSync(page, "utf8").match(SVG_LOWERCASE_ATTR_RE) ?? []).length;
  if (count > 0) {
    offenders.push(`${path.relative(distDir, page)} (${count})`);
  }
}

if (offenders.length > 0) {
  console.error(
    `[check-math-svg] found lowercase viewbox on <svg> in ${offenders.length} page(s):`,
  );
  for (const offender of offenders.slice(0, 20)) {
    console.error(`  - ${offender}`);
  }
  if (offenders.length > 20) {
    console.error(`  ... and ${offenders.length - 20} more`);
  }
  process.exit(1);
}

console.log("[check-math-svg] all <svg> math attributes use correct casing.");

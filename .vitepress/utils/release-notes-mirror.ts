import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";

export interface MirroredReleasePage {
  params: {
    slug: string;
  };
  content: string;
}

/**
 * Rewrite relative markdown links when mirroring `guide_cloud/general/*` into
 * `self_host/general/*` so intra-release links stay inside `self_host/general/`
 * and cross-section links resolve to their canonical paths.
 */
function rewriteRelativeLinks(markdown: string, sourceRelPath: string): string {
  const sourceDir = path.posix.dirname(sourceRelPath);
  const lines = markdown.split("\n");
  let inFence = false;

  return lines
    .map((line) => {
      if (/^\s*```/.test(line)) {
        inFence = !inFence;
        return line;
      }
      if (inFence) return line;

      return line.replace(
        /(!?\[[^\]]*\])\(([^)\s]+)(\s+"[^"]*")?\)/g,
        (match, label, rawUrl, title = "") => {
          // Keep image syntax, external URLs, anchors, and root-relative links untouched.
          if (
            label.startsWith("!") ||
            /^(?:https?:|mailto:|#)/.test(rawUrl) ||
            rawUrl.startsWith("/")
          ) {
            return match;
          }

          const hashIndex = rawUrl.indexOf("#");
          const rawPath = hashIndex === -1 ? rawUrl : rawUrl.slice(0, hashIndex);
          const hash = hashIndex === -1 ? "" : rawUrl.slice(hashIndex);
          if (!rawPath) return match;

          const hasTrailingSlash = rawPath.endsWith("/");
          const resolved = path.posix.resolve("/" + sourceDir, rawPath);
          const mappedTarget = resolved.startsWith("/guide_cloud/general/")
            ? "/self_host/general/" + resolved.slice("/guide_cloud/general/".length)
            : resolved;

          const targetWithSlash =
            hasTrailingSlash && !mappedTarget.endsWith("/") ? `${mappedTarget}/` : mappedTarget;
          const mirrorDir = "/" + sourceDir.replace(/^guide_cloud\/general/, "self_host/general");
          let rewritten = path.posix.relative(mirrorDir, targetWithSlash);
          if (hasTrailingSlash && !rewritten.endsWith("/")) {
            rewritten += "/";
          }
          if (!rewritten.startsWith(".")) {
            rewritten = `./${rewritten}`;
          }

          return `${label}(${rewritten}${hash}${title})`;
        },
      );
    })
    .join("\n");
}

export function loadMirroredReleasePages(locale: "zh" | "en"): MirroredReleasePage[] {
  const generalRoot = path.resolve(process.cwd(), locale, "guide_cloud/general");
  const releaseNotesDir = path.join(generalRoot, "release-notes");

  const entries: Array<{ slug: string; sourceRelPath: string; absPath: string }> = [
    {
      slug: "changelog",
      sourceRelPath: "guide_cloud/general/changelog.md",
      absPath: path.join(generalRoot, "changelog.md"),
    },
  ];

  const noteFiles = readdirSync(releaseNotesDir)
    .filter((name) => name.endsWith(".md"))
    .sort();

  for (const fileName of noteFiles) {
    const baseName = fileName.slice(0, -3);
    entries.push({
      slug: `release-notes/${baseName}`,
      sourceRelPath: `guide_cloud/general/release-notes/${fileName}`,
      absPath: path.join(releaseNotesDir, fileName),
    });
  }

  return entries.map(({ slug, sourceRelPath, absPath }) => ({
    params: { slug },
    content: rewriteRelativeLinks(readFileSync(absPath, "utf8"), sourceRelPath),
  }));
}

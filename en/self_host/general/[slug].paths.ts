import { loadMirroredReleasePages } from "../../../.vitepress/utils/release-notes-mirror.ts";

export default {
  watch: ["../../guide_cloud/general/changelog.md", "../../guide_cloud/general/release-notes/*.md"],
  paths() {
    return loadMirroredReleasePages("en");
  },
};

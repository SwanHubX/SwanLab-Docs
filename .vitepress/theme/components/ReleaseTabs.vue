<script setup lang="ts">
/* APP Release Notes / SDK Changelog 的页内切换条。
 * 采用路由式切换（两个独立页面），保证每页可分享、可被搜索收录；
 * 文案跟随站点语言，链接自动补 /en 前缀。 */
import { computed } from "vue";
import { useData, useRoute } from "vitepress";

const { lang } = useData();
const route = useRoute();

const isEn = computed(() => lang.value.toLowerCase().startsWith("en"));
const prefix = computed(() => (isEn.value ? "/en" : ""));
const currentPath = computed(() => route.path.replace(/\.html$/, "").replace(/\/$/, ""));

const tabs = computed(() => [
  {
    label: isEn.value ? "Release Notes" : "发布说明",
    path: "/guide_cloud/general/releasenotes",
  },
  {
    label: isEn.value ? "Changelog" : "SDK 更新日志",
    path: "/guide_cloud/general/changelog",
  },
]);

const isActive = (path: string) => currentPath.value === prefix.value + path;
</script>

<template>
  <nav class="release-tabs" aria-label="Release notes">
    <a
      v-for="tab in tabs"
      :key="tab.path"
      :href="prefix + tab.path"
      :class="{ active: isActive(tab.path) }"
    >
      {{ tab.label }}
    </a>
  </nav>
</template>

<style scoped>
.release-tabs {
  display: flex;
  gap: 4px;
  margin: 20px 0 28px;
  border-bottom: 1px solid var(--vp-c-divider);
}

.release-tabs a {
  position: relative;
  padding: 10px 14px 11px;
  color: var(--vp-c-text-2);
  font-size: 14px;
  font-weight: 500;
  text-decoration: none;
  white-space: nowrap;
  transition: color 0.2s;
}

.release-tabs a:hover {
  color: var(--vp-c-text-1);
}

.release-tabs a.active {
  color: var(--vp-c-brand-1);
}

.release-tabs a.active::after {
  content: "";
  position: absolute;
  right: 10px;
  bottom: -1px;
  left: 10px;
  height: 2px;
  border-radius: 2px;
  background: var(--vp-c-brand-1);
}
</style>

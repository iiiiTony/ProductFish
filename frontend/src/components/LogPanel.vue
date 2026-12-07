<template>
  <div class="log-panel" :class="{ collapsed }">
    <div v-if="!collapsed" class="resize-handle" :title="$t('logPanel.dragToResize')" @mousedown.prevent="startResize"></div>
    <div class="log-header" @dblclick="toggleCollapsed">
      <span class="log-title">{{ title }}</span>
      <span class="log-actions">
        <span class="log-id">{{ id }}</span>
        <button v-if="!collapsed" class="log-btn" :title="maximized ? $t('logPanel.restore') : $t('logPanel.maximize')" @click="toggleMaximized">
          {{ maximized ? '⤡' : '⤢' }}
        </button>
        <button class="log-btn" :title="collapsed ? $t('logPanel.expand') : $t('logPanel.collapse')" @click="toggleCollapsed">
          {{ collapsed ? '▴' : '▾' }}
        </button>
      </span>
    </div>
    <div v-show="!collapsed" class="log-body" :style="{ height: `${bodyHeight}px` }">
      <slot />
    </div>
  </div>
</template>

<script setup>
import { computed, onUnmounted, ref } from 'vue'

defineProps({
  title: { type: String, required: true },
  id: { type: String, default: '' }
})

// 所有步骤共用同一份设置，切换页面后保持用户调整过的大小
const STORAGE_KEY = 'productfish.logPanel'
const MIN_HEIGHT = 60
const DEFAULT_HEIGHT = 100

const saved = (() => {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY)) || {} } catch { return {} }
})()

const height = ref(saved.height || DEFAULT_HEIGHT)
const collapsed = ref(Boolean(saved.collapsed))
const maximized = ref(false)

const maxHeight = () => Math.round(window.innerHeight * 0.75)
const bodyHeight = computed(() => (maximized.value ? maxHeight() : Math.min(height.value, maxHeight())))

const persist = () => {
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ height: height.value, collapsed: collapsed.value }))
}

const toggleCollapsed = () => {
  collapsed.value = !collapsed.value
  persist()
}

const toggleMaximized = () => {
  maximized.value = !maximized.value
}

let startY = 0
let startHeight = 0

const onMove = (event) => {
  height.value = Math.max(MIN_HEIGHT, Math.min(maxHeight(), startHeight + startY - event.clientY))
}

const stopResize = () => {
  window.removeEventListener('mousemove', onMove)
  window.removeEventListener('mouseup', stopResize)
  document.body.style.userSelect = ''
  persist()
}

const startResize = (event) => {
  startY = event.clientY
  startHeight = bodyHeight.value
  maximized.value = false
  document.body.style.userSelect = 'none'
  window.addEventListener('mousemove', onMove)
  window.addEventListener('mouseup', stopResize)
}

onUnmounted(stopResize)
</script>

<style scoped>
.log-panel {
  position: relative;
  background: #000;
  color: #DDD;
  padding: 16px;
  font-family: 'JetBrains Mono', monospace;
  border-top: 1px solid #222;
  flex-shrink: 0;
}

.log-panel.collapsed {
  padding-top: 8px;
  padding-bottom: 8px;
}

.resize-handle {
  position: absolute;
  top: -3px;
  left: 0;
  right: 0;
  height: 7px;
  cursor: ns-resize;
  z-index: 2;
}

.resize-handle:hover {
  background: rgba(255, 87, 34, 0.5);
}

.log-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  border-bottom: 1px solid #333;
  padding-bottom: 8px;
  margin-bottom: 8px;
  font-size: 10px;
  color: #666;
  user-select: none;
}

.collapsed .log-header {
  border-bottom: none;
  padding-bottom: 0;
  margin-bottom: 0;
}

.log-title {
  text-transform: uppercase;
  letter-spacing: 0.1em;
}

.log-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.log-btn {
  background: none;
  border: 1px solid #333;
  border-radius: 3px;
  color: #888;
  cursor: pointer;
  font-size: 11px;
  line-height: 1;
  padding: 2px 6px;
}

.log-btn:hover {
  color: #FFF;
  border-color: #666;
}

.log-body {
  display: flex;
  flex-direction: column;
}

/* 各步骤里的日志列表原本固定 100px 高，由面板接管高度 */
.log-body :deep(.log-content) {
  height: 100% !important;
  flex: 1;
}
</style>

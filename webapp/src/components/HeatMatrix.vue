<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import type { ModelData, OverviewRow } from '../types'
import { SIGNAL_META } from '../types'

const props = defineProps<{ data: ModelData; selected: string }>()
const emit = defineEmits<{ (e: 'select', code: string): void }>()

// 小屏只展示最近几日,避免横向挤压(保留 overflow-x 兜底)
const winW = ref(typeof window === 'undefined' ? 1280 : window.innerWidth)
const onResize = () => { winW.value = window.innerWidth }
onMounted(() => window.addEventListener('resize', onResize))
onBeforeUnmount(() => window.removeEventListener('resize', onResize))
const maxCols = computed(() => (winW.value < 480 ? 6 : winW.value < 768 ? 9 : 999))
const visDates = computed(() => props.data.dates.slice(-maxCols.value))
const visFgi = (r: OverviewRow) => r.fgi.slice(-maxCols.value)

function cellColor(v: number): { background: string; color: string } {
  const a = Math.min(Math.abs(v), 100) / 100 * 0.82 + 0.08
  const bg = v >= 0 ? `rgba(231, 76, 60, ${a.toFixed(2)})` : `rgba(39, 174, 96, ${a.toFixed(2)})`
  const fg = Math.abs(v) > 45 ? '#fff' : 'rgba(0,0,0,0.75)'
  return { background: bg, color: fg }
}
const fmt = (v: number) => (v > 0 ? '+' : '') + v.toFixed(0)
const lastFgi = (r: OverviewRow) => r.fgi[r.fgi.length - 1] ?? 0
const sorted = () => [...props.data.rows].sort((a, b) => lastFgi(a) - lastFgi(b))
</script>

<template>
  <div style="overflow-x: auto;">
    <table class="matrix">
      <thead>
        <tr>
          <th class="name">指数</th>
          <th v-for="d in visDates" :key="d">{{ d.slice(5) }}</th>
          <th>环比</th>
          <th>乖离</th>
          <th>分区</th>
          <th>信号</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="r in sorted()" :key="r.code" :class="{ selected: r.code === selected }"
            @click="emit('select', r.code)">
          <td class="name"><b>{{ r.name }}</b></td>
          <td v-for="(v, i) in visFgi(r)" :key="i">
            <span class="cell" :style="cellColor(v)">{{ fmt(v) }}</span>
          </td>
          <td :class="(r.compare ?? 0) >= 0 ? 'pos' : 'neg'">{{ (r.compare ?? 0) > 0 ? '+' : '' }}{{ (r.compare ?? 0).toFixed(0) }}</td>
          <td :class="(r.deviation ?? 0) >= 0 ? 'pos' : 'neg'">{{ (r.deviation ?? 0).toFixed(0) }}</td>
          <td class="muted">{{ r.zone }}</td>
          <td><span class="badge" :style="{ background: SIGNAL_META[r.signal].color }"
                    :title="r.signal_label">{{ SIGNAL_META[r.signal].short }}</span></td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'
import echarts from '../echarts'
import type { EChartsType } from 'echarts/core'
import type { Breadth } from '../types'
import { useViewportChange } from '../useViewport'

const props = defineProps<{ breadth: Breadth }>()
const el = ref<HTMLDivElement>()
let chart: EChartsType | null = null

function render() {
  if (!el.value) return
  if (!chart) chart = echarts.init(el.value)
  const b = props.breadth
  const dates = b.dates.map((d) => d.slice(5))
  chart.setOption({
    tooltip: { trigger: 'axis' },
    legend: { top: 0, data: ['贪婪家数', '恐慌家数'] },
    grid: [
      { left: 56, right: 16, top: 28, height: '30%' },
      { left: 56, right: 16, top: '62%', height: '26%' },
    ],
    xAxis: [
      { type: 'category', data: dates, axisLabel: { show: false } },
      { type: 'category', gridIndex: 1, data: dates },
    ],
    yAxis: [
      { name: 'ETF', splitLine: { lineStyle: { color: '#eef1f5' } } },
      { gridIndex: 1, name: '个股', splitLine: { lineStyle: { color: '#eef1f5' } } },
    ],
    series: [
      {
        name: '贪婪家数', type: 'line', data: b.etf_greed, stack: 'etf', areaStyle: { opacity: 0.35 },
        lineStyle: { width: 0 }, itemStyle: { color: '#e74c3c' }, showSymbol: false,
      },
      {
        name: '恐慌家数', type: 'line', data: b.etf_fear, stack: 'etf', areaStyle: { opacity: 0.35 },
        lineStyle: { width: 0 }, itemStyle: { color: '#27ae60' }, showSymbol: false,
      },
      {
        name: '贪婪家数', type: 'line', xAxisIndex: 1, yAxisIndex: 1, data: b.stock_greed,
        stack: 'stock', areaStyle: { opacity: 0.35 }, lineStyle: { width: 0 },
        itemStyle: { color: '#e74c3c' }, showSymbol: false,
      },
      {
        name: '恐慌家数', type: 'line', xAxisIndex: 1, yAxisIndex: 1, data: b.stock_fear,
        stack: 'stock', areaStyle: { opacity: 0.35 }, lineStyle: { width: 0 },
        itemStyle: { color: '#27ae60' }, showSymbol: false,
      },
    ],
  }, { notMerge: true })
}
function onResize() { chart?.resize() }
useViewportChange(onResize)
onMounted(() => { render() })
onBeforeUnmount(() => { chart?.dispose(); chart = null })
</script>

<template>
  <div ref="el" class="chart" style="height: 380px;"></div>
</template>

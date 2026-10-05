<script setup lang="ts">
import { ref, computed, watch } from 'vue'
import type { Overview, Breadth, History, ModelName, EtfFgi } from './types'
import { loadOverview, loadBreadth, loadHistory, loadEtfFgi } from './api'
import MarketSnapshot from './components/MarketSnapshot.vue'
import HeatMatrix from './components/HeatMatrix.vue'
import IndexDetail from './components/IndexDetail.vue'
import BreadthChart from './components/BreadthChart.vue'
import EtfPanel from './components/EtfPanel.vue'

const overview = ref<Overview | null>(null)
const breadth = ref<Breadth | null>(null)
const etf = ref<EtfFgi | null>(null)
const model = ref<ModelName>('critic')
const selectedCode = ref<string>('')
const historyMap = ref<Record<string, History>>({})
const error = ref('')

const modelData = computed(() => overview.value?.models[model.value] ?? null)
const currentHistory = computed(() =>
  selectedCode.value ? historyMap.value[selectedCode.value] ?? null : null)

Promise.all([loadOverview(), loadBreadth()])
  .then(([o, b]) => {
    overview.value = o
    breadth.value = b
    const rows = o.models[model.value].rows
    selectedCode.value = rows[0]?.code ?? ''
  })
  .catch((e: unknown) => { error.value = String(e) })

// ETF 标的数据独立加载:缺失(未跑 etf_fgi.py)不影响主视图
loadEtfFgi().then((e) => { etf.value = e }).catch(() => {})

watch(selectedCode, async (code) => {
  if (!code || historyMap.value[code]) return
  try { historyMap.value[code] = await loadHistory(code) }
  catch (e) { error.value = String(e) }
})
</script>

<template>
  <div class="page-head">
    <h1>恐贪指数</h1>
    <span class="sub">Fear &amp; Greed Index · CRITIC 客观权重(零拟合参数)</span>
    <div class="seg" v-if="overview">
      <button :class="{ active: model === 'critic' }" @click="model = 'critic'">CRITIC 客观权重</button>
      <button :class="{ active: model === 'equal' }" @click="model = 'equal'">等权</button>
    </div>
  </div>

  <div v-if="error" class="card">数据加载失败:{{ error }}</div>

  <MarketSnapshot v-if="overview && breadth" :overview="overview" :breadth="breadth" :model="model" />

  <div class="card" v-if="modelData">
    <h3>恐贪矩阵 <span class="muted">(点击行查看详情,红=贪婪 绿=恐惧)</span></h3>
    <HeatMatrix :data="modelData" :selected="selectedCode" @select="selectedCode = $event" />
  </div>

  <div class="card" v-if="currentHistory">
    <IndexDetail :history="currentHistory" :model="model" />
  </div>

  <div class="card" v-if="etf">
    <h3>ETF 标的贪恐 <span class="muted">(etf-coef 交易标的 · 主题标签跟踪 · 点击标签筛选)</span></h3>
    <EtfPanel :data="etf" :model="model" />
  </div>

  <div class="card" v-if="breadth">
    <h3>市场宽度 <span class="muted">(全市场 ETF / 个股 贪恐家数)</span></h3>
    <BreadthChart :breadth="breadth" />
  </div>

  <div class="footer-note">
    公式:FGI = clip( Σ w·[强度(52周位置) + 波动带(布林位置) + 动量(RSI6) + 趋势(波动率标准化动量)], -100, 100 )<br />
    权重由 CRITIC 客观赋权法逐日计算(w ∝ σ × Σ(1−corr)),无未来函数 · 详见 METHODOLOGY.md · 仅供研究,不构成投资建议
  </div>
</template>

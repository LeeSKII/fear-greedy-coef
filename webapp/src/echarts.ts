// echarts 按需引入:只注册本项目用到的图表与组件,避免全量包(1.1MB -> ~400KB)
// 用到的能力:K线(candlestick) + 折线(line, 含堆叠面积) + 双 grid/联动 dataZoom + markLine。
import * as echarts from 'echarts/core'
import { CandlestickChart, LineChart } from 'echarts/charts'
import {
  AxisPointerComponent,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  MarkAreaComponent,
  TooltipComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([
  CandlestickChart,
  LineChart,
  AxisPointerComponent,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  MarkAreaComponent,
  TooltipComponent,
  CanvasRenderer,
])

export default echarts
export type { EChartsType } from 'echarts/core'

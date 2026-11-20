import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  base: './',
  plugins: [vue()],
  server: { port: 5173, host: true },
  build: {
    // echarts 按需引入后仍约 556KB(超过默认 500KB 阈值);已独立成 chunk 且带内容 hash,
    // 业务改动不会让它重新下载,故把阈值提到 600,避免每次构建都刷同一条已知告警
    chunkSizeWarningLimit: 600,
    rollupOptions: {
      output: {
        // echarts 体积最大且与数据更新无关,独立成 chunk:业务代码改动不再让它失效
        manualChunks: {
          echarts: ['echarts/core', 'echarts/charts', 'echarts/components', 'echarts/renderers'],
          vue: ['vue'],
        },
      },
    },
  },
})

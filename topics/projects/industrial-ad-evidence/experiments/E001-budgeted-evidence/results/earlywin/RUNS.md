# K 分支运行清单

[决策树](TREE.md) · [质量与阈值](REPORT.md) · [实现](../../earlywin/README.md)

按实际入口位于 `earlywin/` 的 Run 统计。点击标签查看完整启动参数、样本切分、父依赖、硬件和仓外证据。GPU 小时含失败与探查，不重复计入其他分支的父依赖。

| 阶段 | 通过 / 总数 | GPU 小时 | 最长墙钟秒 | 运行记录 |
| --- | ---: | ---: | ---: | --- |
| K01 | 1/2 | 0.0086 | 17.04 | [K01](../runs/20261226T215557Z-gpu39-070cec9822534173b8d12408d84aa964.json) · [K01r](../runs/20261226T215654Z-gpu39-d85845cae56649908c837dd1c96244ab.json) |
| K02 | 7/7 | 0.1110 | 74.64 | [K02-probe](../runs/20261226T215759Z-gpu39-63fc9ea7e345450fa4eef5a369c63bd7.json) · [K02-bottle_cap](../runs/20261226T215936Z-gpu39-9e04d086d5364aa792e37b3a92741c8f.json) · [K02-usb_adaptor](../runs/20261226T215936Z-gpu39-899d246610c146a6a99a7228b3cc9d76.json) · [K02-plastic_plug](../runs/20261226T220020Z-gpu39-aee35e43ed33480f821fc55aa83621e1.json) · [K02-end_cap](../runs/20261226T220037Z-gpu39-7b0e174f4ca34c788cbd87ba3ef935d9.json) · [K02-tape](../runs/20261226T220134Z-gpu39-7b29584c0ca340dcb18ae99457c7709f.json) · [K02-audiojack](../runs/20261226T220205Z-gpu39-1ca9bfb7403747c18181419b3d73c8c5.json) |
| K05 | 1/1 | 0.0000 | 28.19 | [K05-pixels](../runs/20261226T220254Z-gpu39-f65b949e796f48049da67eb8d376d497.json) |
| K03 | 1/1 | 0.0000 | 9.06 | [K03-score](../runs/20261226T220322Z-gpu39-7e5fcd9d7d57488dad8d4ad8abd4b2c0.json) |
| K04 | 3/3 | 0.1120 | 356.90 | [K04-probe](../runs/20261226T220332Z-gpu39-ad51da60a02a4c31bb182bc7767bd260.json) · [K04m-probe](../runs/20261226T220405Z-gpu39-d3e33db9e7d141af82efb0cf5a7c23ed.json) · [K04m-measure](../runs/20261226T220430Z-gpu39-caa17ef27bef488698d9ef9eb582ff35.json) |
| K06 | 2/2 | 0.0244 | 64.81 | [K06-probe](../runs/20261226T220501Z-gpu39-a889bd21385d4adbb749527e53bd6e77.json) · [K06-exact](../runs/20261226T220538Z-gpu39-da82d651bd1d47c89685717a2e8ecb6e.json) |
| K07 | 2/2 | 0.0416 | 131.70 | [K07-probe](../runs/20261226T220648Z-gpu39-6c4da5d4955d403f9601a428185e2db6.json) · [K07-measure](../runs/20261226T220706Z-gpu39-6fb0f9d90b034d68add7a6ece2f7e624.json) |
| K08 | 2/2 | 0.0503 | 163.05 | [K08-probe](../runs/20261226T220920Z-gpu39-2d2efe34cc0f4da2a78fad9a6d69f4dc.json) · [K08-context](../runs/20261226T220939Z-gpu39-3a099c92c1d64912b28c6e935eda0f50.json) |
| K10 | 1/1 | 0.0000 | 2.20 | [K10-latency](../runs/20261226T221029Z-gpu39-55b48264c70b437f9a970326e7757271.json) |
| K09 | 1/1 | 0.0000 | 6.96 | [K09-context](../runs/20261226T221224Z-gpu39-48386440f4a942f79ee2c9d7e31efba8.json) |
| K11 | 2/2 | 0.0396 | 126.30 | [K11-probe](../runs/20261226T221241Z-gpu39-df0e8584d60342c6a361dde1b659168b.json) · [K11-compact](../runs/20261226T221258Z-gpu39-7005425a64ec4a09b455ec17be2f81fa.json) |
| K12 | 2/2 | 0.0593 | 194.91 | [K12-probe](../runs/20261226T221331Z-gpu39-db42734ea2924ed8b7f11841fa795db7.json) · [K12-bridge](../runs/20261226T221351Z-gpu39-ec79ef11b3b34e8c9f89dade0a4a57ff.json) |
| K15 | 2/2 | 0.0290 | 86.83 | [K15-probe](../runs/20261226T221510Z-gpu39-2294a9deff8d4c84aab6ec46e0c7d63a.json) · [K15-cache](../runs/20261226T221528Z-gpu39-6540df0acd64414ca084039cfa475689.json) |
| K13 | 1/1 | 0.0000 | 7.66 | [K13-score](../runs/20261226T221706Z-gpu39-18afdfe6353344ae9756ca11ae91d17e.json) |
| K16 | 1/1 | 0.0000 | 6.86 | [K16-score](../runs/20261226T221707Z-gpu39-b33276b4acd14b7aae875bed6bd66d8f.json) |
| K14 | 2/2 | 0.1001 | 333.43 | [K14-probe](../runs/20261226T221733Z-gpu39-28eb20e02a4e44c498c4c7de057df0b6.json) · [K14-measure](../runs/20261226T221801Z-gpu39-aba01642320e4f5fb3ee9e9c108f7b27.json) |
| K18 | 2/2 | 0.0494 | 160.55 | [K18-probe](../runs/20261226T221836Z-gpu39-378b68a24d4048e7959368a23b46059c.json) · [K18-swap](../runs/20261226T221854Z-gpu39-894147bf6cdb4860a1d47b9a8b378e7e.json) |
| K19 | 1/1 | 0.0000 | 6.71 | [K19-score](../runs/20261226T222138Z-gpu39-a8c2c645a1434573806594ce69419402.json) |
| K20 | 1/2 | 0.0000 | 7.51 | [K20-parts](../runs/20261226T222234Z-gpu39-30ff3f5248f546f2aa27be06f226c6e2.json) · [K20r-parts](../runs/20261226T222253Z-gpu39-2341a493adf247c39bc85e28d2f2ae43.json) |
| K17 | 1/1 | 0.0000 | 6.67 | [K17-pairs](../runs/20261226T222337Z-gpu39-bbc68853eb21480d9e4d9c7995ccf1de.json) |
| K21 | 7/7 | 0.0849 | 60.83 | [K21-probe](../runs/20261226T222543Z-gpu39-216177c8871f4a96841ed5d4413325de.json) · [K21-bottle_cap](../runs/20261226T222603Z-gpu39-35a99004f6d3414a997854303b768fe9.json) · [K21-usb_adaptor](../runs/20261226T222603Z-gpu39-732bcb9af50e411a8ba2d4a1fceb5539.json) · [K21-audiojack](../runs/20261226T222636Z-gpu39-b98941d1a7e7462eaad6860497c52ce9.json) · [K21-tape](../runs/20261226T222643Z-gpu39-fd739bf61c2b44cd8a658db9217e3398.json) · [K21-plastic_plug](../runs/20261226T222728Z-gpu39-d3472a7fe24949c4b6b0743ed626307c.json) · [K21-end_cap](../runs/20261226T222734Z-gpu39-40edb7c4c91e4ecda9bc1c9ae6b2e57f.json) |
| K22 | 1/1 | 0.0000 | 10.63 | [K22-score](../runs/20261226T222832Z-gpu39-ee9f6268d7bd4c29869ed83f987057ab.json) |
| K23 | 1/1 | 0.0000 | 10.33 | [K23-context](../runs/20261226T222843Z-gpu39-af8b17b0fc15450388a32d1d587c38c6.json) |
| K24 | 1/1 | 0.0000 | 10.04 | [K24-factors](../runs/20261226T222932Z-gpu39-1c6260eb7de54764bde98f4ffbb4be91.json) |
| K25 | 1/1 | 0.0000 | 21.56 | [K25-opportunity](../runs/20261226T223058Z-gpu39-eda00e85abc747adb5f80d0fad0b07e9.json) |
| K26 | 1/1 | 0.0000 | 9.28 | [K26-bounded](../runs/20261226T223222Z-gpu39-b7c2170f421c4b7889d765f3fa55b3bd.json) |
| K27 | 1/1 | 0.0000 | 6.92 | [K27-stage](../runs/20261226T223322Z-gpu39-4c231c3c773548449971ac60415f25cb.json) |
| K28 | 8/8 | 0.1245 | 92.72 | [K28-probe](../runs/20261226T223426Z-gpu39-549cb52fcf984941a2b9ecb2f5f461df.json) · [K28s-probe](../runs/20261226T223448Z-gpu39-5ae5279f5d2945639c5bca3bca1280ca.json) · [K28-usb_adaptor](../runs/20261226T223505Z-gpu39-a54177a8a1634b6ab061a8858763daba.json) · [K28-bottle_cap](../runs/20261226T223505Z-gpu39-8b1ee66a19db4cafaacb8a14f2892326.json) · [K28-audiojack](../runs/20261226T223552Z-gpu39-49b0166934154adebf6616a4cbed94f3.json) · [K28-tape](../runs/20261226T223557Z-gpu39-03c3fc444bb84db28744bca08c22d52a.json) · [K28-plastic_plug](../runs/20261226T223708Z-gpu39-fabbf69f5f2e48c9ae1bd8c5e73a588b.json) · [K28-end_cap](../runs/20261226T223712Z-gpu39-5e75fae09bae40eaa89bdbd4e7b426b3.json) |
| K29 | 1/1 | 0.0000 | 10.27 | [K29-score](../runs/20261226T223843Z-gpu39-99c29364261d4e49872e13dd22575e39.json) |
| K30 | 2/2 | 0.0967 | 325.63 | [K30-probe](../runs/20261226T223920Z-gpu39-20bb9e2da1d34223b9a2a3d8f0eef9a1.json) · [K30-measure](../runs/20261226T223946Z-gpu39-fba1bd5c44514934a33793b32fb279f0.json) |
| K32 | 1/1 | 0.0000 | 8.23 | [K32-stops](../runs/20261226T224139Z-gpu39-3a39b62085094b9592ca77e608cf32a4.json) |
| K33 | 1/1 | 0.0000 | 7.18 | [K33-tail](../runs/20261226T224253Z-gpu39-f2128e9d3db74d84b5286a4d4d1fb91b.json) |
| K34 | 1/1 | 0.0000 | 9.75 | [K34-delete](../runs/20261226T224344Z-gpu39-11de7d97142d4e0e94b91ace5f807725.json) |
| K31 | 1/1 | 0.0000 | 2.41 | [K31-latency](../runs/20261226T224515Z-gpu39-551fafd0702d494e8e4343fa726b1e53.json) |
| 合计 | 64/66 | 0.9314 | 356.90 | K01 首探与 K20 首次汇总失败，K01r 与 K20r 修复后通过 |

# Y 分支运行清单

[决策树](TREE.md) · [质量与阈值](REPORT.md) · [真实工件](REAL.md)

按实际入口位于 `susceptibility/` 的 Run 统计。点击标签查看完整启动参数、样本切分、父依赖、硬件和仓外证据。GPU 小时含失败与探查，不重复计入其他分支的父依赖。

| 阶段 | 通过 / 总数 | GPU 小时 | 最长墙钟秒 | 运行记录 |
| --- | ---: | ---: | ---: | --- |
| Y01 | 2/2 | 0.0096 | 17.38 | [Y01-3B](../runs/20261226T212948Z-gpu39-4aa36559f0a0418eaf16f52d257357ff.json) · [Y01-7B](../runs/20261226T212948Z-gpu39-8079675ce2ca4f0a9513487500c96053.json) |
| Y02 | 13/15 | 0.7456 | 352.50 | [Y02-7B-bottle_cap](../runs/20261226T213027Z-gpu39-eaa9e55e48d74451acb5f597002d5d0e.json) · [Y02-3B-tape](../runs/20261226T213027Z-gpu39-04d4a7a26ebd42b0bc655866084fe77d.json) · [Y02-3B-bottle_cap](../runs/20261226T213044Z-gpu39-1ff58206222645939112f72e203a2569.json) · [Y02F](../runs/20261226T213135Z-gpu39-28aa6e449cea40d6a6a0a6f12dab6ee9.json) · [Y02-7B-tape](../runs/20261226T213315Z-gpu39-08ca352ac7f5498591a0d340f0db9a12.json) · [Y02-3B-usb_adaptor](../runs/20261226T213319Z-gpu39-8937ec14aef2462186cafaef07caa202.json) · [Y02-7B-usb_adaptor](../runs/20261226T213323Z-gpu39-8d0793717c054691b21fcbafaba53979.json) · [Y02-3B-plastic_plug](../runs/20261226T213600Z-gpu39-665c8ee7a9bd453ab65ea6eef75ac71b.json) · [Y02-7B-end_cap](../runs/20261226T213603Z-gpu39-d2b1cbdbd9594417af056d55f4730677.json) · [Y02-3B-end_cap](../runs/20261226T213604Z-gpu39-df094fd3ecee460bbfbd463b8a0706cc.json) · [Y02-7B-plastic_plug](../runs/20261226T213843Z-gpu39-e4ce4e9229d14f8c90408c3b3cb98d94.json) · [Y02-3B-audiojack](../runs/20261226T213844Z-gpu39-380bf5db875142b8b8c19e4483a94a2f.json) · [Y02r-7B-plastic_plug](../runs/20261226T213947Z-gpu39-57f27ffd53b44258b31cd997d8cca95c.json) · [Y02r-3B-audiojack](../runs/20261226T213947Z-gpu39-51c386d5ff044544bee277235319ae7c.json) · [Y02-7B-audiojack](../runs/20261226T214519Z-gpu39-60ada1dad50f45b28425563ab49cda71.json) |
| Y03 | 5/5 | 0.0000 | 3.89 | [Y03-probe](../runs/20261226T213244Z-gpu39-68ccdd6204c549218faf4801383de384.json) · [Y03-bottle](../runs/20261226T213323Z-gpu39-edb0258da26240d89a5f5b498ffb30b4.json) · [Y03b-bottle](../runs/20261226T213342Z-gpu39-a54043ffb8bc41edac1262624f757b5d.json) · [Y03-int](../runs/20261226T213843Z-gpu39-80a068bfb6894945824ffb03c4ba5c13.json) · [Y03-all](../runs/20261226T215107Z-gpu39-0c49429278a74a66b64c6ae9e4731d6d.json) |
| Y04 | 2/2 | 0.0000 | 0.65 | [Y04-probe](../runs/20261226T213436Z-gpu39-058ebfb154874489a85da9be590e29c2.json) · [Y04-int](../runs/20261226T213850Z-gpu39-ea860f109fea474295fa975accbebad2.json) |
| Y05 | 3/3 | 0.0000 | 5.45 | [Y05-probe](../runs/20261226T213542Z-gpu39-18760bb034f94d148c885b15cfa27a8d.json) · [Y05-int](../runs/20261226T213856Z-gpu39-0de25e7825644f0a9d1ee04d1d7bc0a8.json) · [Y05-all](../runs/20261226T215115Z-gpu39-7fc986f9e10c4d0591d2d01cbc1f5e7a.json) |
| Y06 | 3/3 | 0.0000 | 1.04 | [Y06-probe](../runs/20261226T213621Z-gpu39-ba3a5485d2c040d98376a0f40a046d56.json) · [Y06-int](../runs/20261226T213856Z-gpu39-2be6902cb5724a6888f21f276b1eea61.json) · [Y06-all](../runs/20261226T215115Z-gpu39-bcbe229f2e994c489788ce8c9bd62366.json) |
| Y07 | 3/3 | 0.0000 | 1.50 | [Y07-probe](../runs/20261226T213721Z-gpu39-ac4dd529142d4e688b870341266b9e04.json) · [Y07-int](../runs/20261226T213856Z-gpu39-353dc3007d5941698463b1b9749b87cf.json) · [Y07-all](../runs/20261226T215115Z-gpu39-f57a8be0d7394f7d8b73e3d8bd30a6e2.json) |
| Y08 | 3/3 | 0.0000 | 2.25 | [Y08-probe](../runs/20261226T213754Z-gpu39-fdeca8787de8457b9bac34d10dae62d3.json) · [Y08-int](../runs/20261226T213856Z-gpu39-213593feb6254db69a332dc27485e87b.json) · [Y08-all](../runs/20261226T215115Z-gpu39-30be2cbc34e145eea18e4655df76a632.json) |
| Y11 | 1/1 | 0.0000 | 1.43 | [Y11-freeze](../runs/20261226T214254Z-gpu39-7f70848ced34418f9d8e6886db542fa2.json) |
| Y12 | 1/2 | 0.0000 | 31.36 | [Y12](../runs/20261226T214345Z-gpu39-26fd1fdc6ad44182b98b82246e3970a0.json) · [Y12r](../runs/20261226T214359Z-gpu39-a9969a6a74484144a939bbbb6165c7fe.json) |
| Y09 | 2/2 | 0.1039 | 191.68 | [Y09-7B](../runs/20261226T214541Z-gpu39-af5b0d15450a4b6d9f3677553759d396.json) · [Y09-3B](../runs/20261226T214544Z-gpu39-0e7d4a8ec1b140089c1ec0030686d8cc.json) |
| Y13 | 1/1 | 0.0000 | 9.52 | [Y13](../runs/20261226T214550Z-gpu39-3b11faefb8d94f70971741e48aa22189.json) |
| Y14 | 1/1 | 0.0000 | 1.99 | [Y14](../runs/20261226T214651Z-gpu39-b834d216ee944aa2a3d1ab125a168706.json) |
| Y10 | 1/1 | 0.0000 | 1.38 | [Y10](../runs/20261226T214854Z-gpu39-5d97c5c3737f488ca446c2b48c884105.json) |
| Y15 | 1/1 | 0.0000 | 0.78 | [Y15](../runs/20261226T215215Z-gpu39-d5ae8ba789174924bf5b6a53bc62b10b.json) |
| 合计 | 42/45 | 0.8592 | 352.50 | Y02 两次导入失败、Y12 列次序检查失败，修复后均通过 |

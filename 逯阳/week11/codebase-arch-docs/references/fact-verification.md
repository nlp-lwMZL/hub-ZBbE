# 事实核验规则（含真实反例）

架构文档最致命的不是写得少，而是**写错了还很有说服力**。读者据此改代码会踩坑，且错误极难自查。
以下每条规则都来自真实翻车。

---

## 规则 1 · 方法名不能凭封装层推断

**错误做法**：看到 `nec-order/pipeline/remote/StockRemoteImpl` 里有 `notifyInventoryAfterOrderPaid()`，就写成「pipeline 调库存的 `notifyInventoryAfterOrderPaid`」。

**事实**：这只是 nec-order 侧的本地包装，库存 provider 的真实方法是 `StockFrontApiService#globalPayOrder(orderCode, tenant)`。

**正确流程**：

```bash
# 1. 找到包装层调用的是哪个 provider 方法
grep -n "stockFrontApiService\.\|stockPortApiService\." path/to/StockRemoteImpl.java
# 2. 到 api 定义文件确认方法签名真实存在
grep -rn "globalPayOrder" --include="*.java" */**/api/
```

**判据**：文档里写的契约名必须能在 `*-api` 的接口文件里 grep 到。方法名与封装名不一致时，两个都写：`globalPayOrder（exceptionhandler 侧封装为 notifyInventoryAfterOrderPaid）`。

---

## 规则 2 · 被注释掉的方法不算调用方

**反例**（真实存在）：

```java
@Override
public RemoteResult<AddOrderResult> addOrder(AddOrderParam p, Tenant t) {
    RemoteResult r = null;
    throw new RuntimeException("No available API");
//  try {
//      r = stockFrontApiService.globalAddOrder(p, t);
//  } ...
}
```

这条 `globalAddOrder` 调用**已废弃**。如果只看 grep 命中就当主链路，会得出完全错误的架构判断。

**正确流程**：

```bash
# 排除行内注释与纯注释行
grep -rn "\.globalAddOrder(" --include="*.java" . \
  | grep -v "public RemoteResult" \
  | grep -vE ":[0-9]+:\s*//"
# 命中的每个位置都要打开看：方法体是真调用，还是 throw / 注释
```

**判据**：命中行要确认三点——① 不在注释里；② 所在方法不是 `throw new RuntimeException("No available API")` 之类的空壳；③ 调用链上游有真实入口。

---

## 规则 3 · 判断「主链路」必须双向验证

单向 grep（从被调方找调用方）会漏掉「调用方已不用它了」的情况。

**反例**：README 曾写「常规下单预占走模型 A 的裸 `incrBy`，至今未 Lua 化，流量最大的路径依赖先扣后回滚」。
实际：`nec-cart` 的 `addOrder` 已被禁用，预占主入口是 `StockSeckillService#AddOrderForSecKill`（历史命名带 SecKill，实际承接全平台预占），走的是模型 B + Lua。**结论完全反了。**

**正确流程**：

```bash
# A. 被调方视角：谁调用我
grep -rn "\.foo(" --include="*.java" . | grep -v "public "
# B. 调用方视角：这个类实际调用哪些 provider 方法
grep -n "public RemoteResult\|Service\." path/to/RemoteImpl.java
```

两种结果取交集，交集为空就是「已无生产调用方」。

**判据**：写「X 是主入口」之前，必须能说出**至少一个**真实调用方文件:行号，且该行不是注释、不在空壳方法里。

---

## 规则 4 · 区分「接口存在」与「接口在用」

- `*-api` 里定义 16 个方法 ≠ 16 个都在用
- 反向也成立：接口名不起眼，但可能是全站主路径（如 `AddOrderForSecKill`）

对外能力清单可以列全（这是契约面），但**主链路描述只能写实际在跑的**。

---

## 规则 5 · 同名概念要辨析

反例：
- `nec-order/purchase-scheduler` 写的 `purchase_orderinfo` ≠ `nec-cart/order-receiver` 写的 `orderinfo`（两张表，同在 `receive` 库）
- `goods-index` 在两代商品中心里语义不同（一个指 MySQL 动态索引表，一个指搜索索引）

**判据**：出现同名但分属不同模块的概念时，显式写「X 的 A ≠ Y 的 A」，并给出各自的库名/前缀。

---

## 规则 6 · 数字要重新数

声明「8765 个 Java 文件」这类总量，交付前重数一遍：

```bash
for d in nec-*/; do printf "%-16s %s\n" "$d" "$(find "$d" -name '*.java' -not -path '*/target/*' | wc -l)"; done
```

曾出现声明 8765、实际 8767 的漂移（漏了某个子项目或重复计入 `target/`）。

---

## 规则 7 · 结论要留证据锚点

推荐格式（三者可选其一）：

- `文件路径:行号` — `reveal.management.exceptionHandler.manager.stock.impl.StockManagerImpl.java:190`
- `类名#方法名` — `StockFrontApiService#globalPayOrder`
- `模块/子模块/类` — `inventory-service/inventory-soa-manager/RedisObjectManagerLuaImpl`

没有证据的判断，明确写「（未确认，需查运维配置）」而不是猜测。已出现过的例子：Redis `maxmemory-policy` 是否为 `noeviction` 无法从代码判定——这类就要标注清楚，而不是断言会超卖。

---

## 自查清单

交付前逐条过：

- [ ] 文档里每个 `XxxService#yyy` 都能在 `*-api` 接口文件中 grep 到
- [ ] 每条「主链路」都有真实调用方 `文件:行号`，且不是注释/空壳方法
- [ ] 每个「已废弃」判断都看过方法体
- [ ] 同名概念都已辨析
- [ ] 所有引用数字都已重新统计
- [ ] 无证据的判断已标注「未确认」

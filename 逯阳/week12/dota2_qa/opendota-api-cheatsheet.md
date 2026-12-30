# opendota-api-cheatsheet

# OpenDota API 接口速查表

> 数据来源：`https://api.opendota.com/api`（官方 OpenAPI 3.0 规范，共 **55 个端点**）
> 实测时间：2026-11-25 ｜ 状态列 ✅ 表示当场调用返回 200

## 0. 基础信息

| 项 | 值 |
| --- | --- |
| Base URL | `https://api.opendota.com/api` |
| 鉴权 | 无 Key 可用；免费 Key 从 [https://www.opendota.com/api-keys](https://www.opendota.com/api-keys) 申请 |
| 限速 | 无 Key：60 次/分、3000 次/天；有 Key：约 300 次/分 |
| 限速查询 | 响应头 `X-Rate-Limit-Remaining-Minute` / `X-Rate-Limit-Remaining-Day`；或 `GET /metadata` |
| CORS | 已开启，会回显 `Access-Control-Allow-Origin`，前端可直连 |
| 返回格式 | JSON（部分接口支持 `?format=xml` 的兼容，不保证） |
| account\_id | 32 位 ID = `SteamID64 - 76561197960265728` |

## 1. 玩家 / 战绩（最常用）

| 接口 | 说明 | 状态 |
| --- | --- | --- |
| `GET /players/{account_id}` | 玩家资料：昵称、头像、`rank_tier`、`leaderboard_rank`、MMR 估算 | ✅ |
| `GET /players/{account_id}/recentMatches` | 最近 20 场（KDA、GPM/XPM、英雄、胜负、`lobby_type`） | ✅ |
| `GET /players/{account_id}/matches` | 全量历史，支持 20+ 过滤参数 | ✅ |
| `GET /players/{account_id}/wl` | 胜/负场数（支持同一套过滤参数） | ✅ |
| `GET /players/{account_id}/heroes` | 各英雄场次与胜率 | ✅ |
| `GET /players/{account_id}/totals` | 聚合统计（各字段的总和/平均值） | ✅ |
| `GET /players/{account_id}/counts` | 分类计数（多杀、补刀区间、物品购买等） | ✅ |
| `GET /players/{account_id}/histograms/{field}` | 单项数据的分布直方图 | ✅ |
| `GET /players/{account_id}/rankings` | 该玩家各英雄的地区排名分位 | ✅ |
| `GET /players/{account_id}/ratings` | 段位/奖章变化历史（替代 MMR 曲线） | ✅（无数据时返回 `[]`） |
| `GET /players/{account_id}/peers` | 常一起玩的队友及共同场次 | ✅ |
| `GET /players/{account_id}/pros` | 与职业选手同场的记录 | ✅ |
| `GET /players/{account_id}/wardmap` | 插眼/反眼热区坐标 | ✅ |
| `GET /players/{account_id}/wordcloud` | 聊天词云 | ✅ |
| `POST /players/{account_id}/refresh` | 强制刷新该玩家数据（最多 500 场），**有调用成本** | — |

### 通用过滤参数（适用于上表 `/players/{id}/*` 系列）

`limit` `offset` `win` `patch` `game_mode` `lobby_type` `region` `date`（如 `date=30` 表示近 30 天）
`lane_role` `hero_id` `is_radiant` `included_account_id` `excluded_account_id`
`with_hero_id` `against_hero_id` `significant` `having` `sort` `project`

`/players/{id}/matches` 还独有 `project`（只返回指定字段，省流量）。

## 2. 比赛

| 接口 | 说明 | 状态 |
| --- | --- | --- |
| `GET /matches/{match_id}` | 单场比赛全量数据（含 `parsed` 标记与 replay 信息） | ✅ |
| `GET /parsedMatches` | 已解析比赛 ID 列表（`?less_than_match_id=` 翻页） | ✅ |
| `GET /publicMatches` | 随机抽样的公开比赛（`min_rank` / `max_rank` / `less_than_match_id`） | ✅ |
| `GET /findMatches` | 按双方阵容查比赛（`teamA` / `teamB` 英雄 ID 列表） | ✅ |
| `POST /request/{match_id}` | 提交解析请求，**计 10 次限速额度** | — |
| `GET /request/{jobId}` | 查询解析任务状态 | — |

## 3. 英雄 / 版本数据

| 接口 | 说明 | 状态 |
| --- | --- | --- |
| `GET /heroes` | 全部英雄基础信息 | ✅ |
| `GET /heroStats` | **核心**：各英雄出场率/胜率，按 1–8 水平分档拆分（`pub_pick`、`pub_win`、`pro_pick`…） | ✅ |
| `GET /heroes/{hero_id}/matchups` | 该英雄对各英雄的克制/被克制胜率 | ✅ |
| `GET /heroes/{hero_id}/durations` | 不同比赛时长区间的胜率 | ✅ |
| `GET /heroes/{hero_id}/itemPopularity` | 出装流行度（按开局/前中后期，基于职业比赛） | ✅ |
| `GET /heroes/{hero_id}/players` | 该英雄的高分玩家列表 | ✅ |
| `GET /heroes/{hero_id}/matches` | 该英雄的近期比赛 | ✅ |

## 4. 排行榜 / 基准值 / 纪录

| 接口 | 说明 | 状态 |
| --- | --- | --- |
| `GET /rankings?hero_id=X` | 单英雄的全球排行榜（按地区分位） | ✅ |
| `GET /topPlayers` | 高分玩家列表（`?turbo=true`） | ⚠️ 响应极慢，常 60s 超时 |
| `GET /benchmarks?hero_id=X&bracket=…&role=core` | 同分段基准线（GPM/XPM/补刀/伤害），做「超过 80% 玩家」必备 | ✅ |
| `GET /records/{field}` | 单项数据历史最高（如 `kills`、`gold_per_min`） | ✅ |
| `GET /distributions` | 按段位与国家的 MMR 分布（历史数据，较旧） | ✅ |

> 注：**不朽天梯具体名次** OpenDota 不提供，需用 Valve 的
> `https://www.dota2.com/webapi/ILeaderboard/GetDivisionLeaderboard/v0001?division=china&leaderboard=0`

## 5. 职业 / 赛事

| 接口 | 说明 | 状态 |
| --- | --- | --- |
| `GET /proPlayers` | 现役/退役职业选手列表 | ✅ |
| `GET /proMatches` | 最近 100 场职业比赛 | ✅ |
| `GET /teams` / `GET /teams/{team_id}` | 战队列表 / 详情 | ✅ |
| `GET /teams/{team_id}/matches` `/players` `/heroes` | 战队比赛 / 曾效力选手 / 常用英雄 | ✅ |
| `GET /leagues` / `GET /leagues/{league_id}` | 联赛列表 / 详情 | ✅ |
| `GET /leagues/{league_id}/matches` | 联赛比赛（不含业余赛事） | ✅ |
| `GET /leagues/{league_id}/matchIds` | 联赛比赛 ID（含业余赛事） | ✅ |
| `GET /leagues/{league_id}/teams` | 参赛战队 | ✅ |

## 6. 实时

| 接口 | 说明 | 状态 |
| --- | --- | --- |
| `GET /live` | 当前进行中的高分段对局（含阵容、经济、`game_time`、`delay`） | ✅（较慢，约 10–30s） |

## 7. 底层工具 / 元数据

| 接口 | 说明 | 状态 |
| --- | --- | --- |
| `GET /search?q=名字` | 按昵称模糊搜索玩家，拿到 `account_id` | ✅ |
| `GET /constants/{resource}` | 静态游戏数据镜像。常用 resource：`heroes` `items` `abilities` `ability_ids` `hero_abilities` `item_ids` `patch` `patches` `regions` `game_mode` `lobby_type` `player_colors` `lane_roles` `countries` `chat_wheel` `order_types` `xp_level` | ✅ |
| `GET /explorer?sql=SELECT …` | **任意 SQL 直查**比赛库，最强也最危险（有独立限速） | ✅ |
| `GET /schema` | 数据库表结构，配合 `/explorer` 使用 | ✅ |
| `GET /metadata` | 站点元数据：当前限速、可用常量等 | ✅ |
| `GET /health` | 服务健康检查与队列积压 | ✅ |
| `GET /scenarios/itemTimings` | 特定出装时间的胜率（≥1400 金物品） | ✅ |
| `GET /scenarios/laneRoles` | 英雄在特定分路的胜率 | ✅ |
| `GET /scenarios/misc` | 其它团队场景统计 | ✅ |

## 8. 最小可用组合

```python
import requests
ACC = 70388657                     # steam32
B = "https://api.opendota.com/api"

# 1) 资料 + 段位
p = requests.get(f"{B}/players/{ACC}").json()
print(p["profile"]["personaname"], p["rank_tier"], p.get("leaderboard_rank"))

# 2) 最近对局
for m in requests.get(f"{B}/players/{ACC}/recentMatches").json()[:5]:
    win = m["radiant_win"] == (m["player_slot"] < 128)
    print(m["match_id"], m["hero_id"], f'{m["kills"]}/{m["deaths"]}/{m["assists"]}', "胜" if win else "负")

# 3) 近 30 天天梯胜率（利用通用过滤参数）
wl = requests.get(f"{B}/players/{ACC}/wl", params={"lobby_type": 7, "date": 30}).json()
print("近30天天梯 胜/负:", wl)

# 4) 英雄版本胜率（1 号分档 = 最低分段）
hs = requests.get(f"{B}/heroStats").json()
top = sorted(hs, key=lambda h: -h["pub_win"])[:5]
print([(h["localized_name"], round(h["pub_win"] * 100, 2)) for h in top])
```

## 9. 注意事项

1. **隐私开关**：玩家关闭「公开比赛数据」后，其 `account_id` 相关接口返回 `[]`（HTTP 仍为 200）。
2. **拿不到精确 MMR**：只有 `rank_tier`（80 = 不朽）与 `leaderboard_rank`；精确分数需连 Game Coordinator（非官方，有账号风险）。
3. `/request/{match_id}`** 与 **`/explorer`** 有额外成本**，务必做本地缓存。
4. `/live`**、**`/topPlayers`** 等重查询响应慢**，建议后台定时拉取后缓存，不要实时转发给前端。
5. **稳定性**：OpenDota 是社区项目（best-effort，无 SLA），生产环境要做降级与兜底。
6. **合规**：Valve 数据仅授权终端用户个人使用，博彩类产品禁止。

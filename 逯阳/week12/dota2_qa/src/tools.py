"""
工具层：把 OpenDota 数据包装成「模型能读的短文本」。

三条设计原则：
  1. **能算的不要让模型算**。胜率、排名、推荐分数都在这里算完，
     模型只负责解释。让 LLM 做除法是幻觉的温床。
  2. **观察结果要短**。一个英雄池 127 行会吃掉几千 token，
     所以每个工具都有默认条数上限，并且明确告诉模型「还有多少没显示」。
  3. **错误也要是人话**。查不到就说查不到，不要把空列表丢给模型让它编。
"""
import logging
from typing import Optional

import opendota as od

logger = logging.getLogger(__name__)

# 推荐算法的收缩系数：把「打了 2 场 100% 胜率」拉回现实
SHRINK_K = 5
# 全局胜率至少要这么多次出场才有参考价值（出场少的英雄胜率噪声极大）
MIN_GLOBAL_PICK = 10000


# ── 内部工具 ──────────────────────────────────────────────────────────────────

def _heroes() -> dict:
    return od.hero_stats()


def _hero_name(hero_id) -> str:
    return _heroes().get(hero_id, {}).get("name") or str(hero_id)


def find_hero(query: str) -> Optional[int]:
    """英雄名/id → hero_id。支持英文名、别名、模糊包含。"""
    q = str(query or "").strip()
    if not q:
        return None
    if q.isdigit():
        hid = int(q)
        return hid if hid in _heroes() else None
    low = q.lower()
    hs = _heroes()
    for hid, h in hs.items():                       # 精确匹配优先
        if h["name"].lower() == low:
            return hid
    for hid, h in hs.items():                       # 再做包含匹配
        if low in h["name"].lower():
            return hid
    return None


def _split_args(arg: str) -> list[str]:
    """
    把 "70388657,10" 拆成 ["70388657","10"]。
    ReAct 的 Action Input 是一个字符串，多参数只能约定分隔符——
    比让模型输出 JSON 更稳（少一层解析失败的可能）。
    """
    return [x.strip() for x in str(arg or "").replace("，", ",").split(",") if x.strip()]


def _fmt_table(headers: list[str], rows: list[list], widths: list[int]) -> str:
    def line(cells):
        return " | ".join(str(c).ljust(w) for c, w in zip(cells, widths))
    out = [line(headers), "-|-".join("-" * w for w in widths)]
    out += [line(r) for r in rows]
    return "\n".join(out)


# ── 工具 1：解析玩家 ──────────────────────────────────────────────────────────

def _remember(shared_state: dict | None, account_id: int, label: str | None = None) -> None:
    """把已解析的玩家记进共享状态，派发 subagent 时直接带上，避免子 agent 重新解析。

    ⚠️ 必须支持**多个玩家**。原来这里只有一个 `account_id` 字段，是覆盖写：
       问「AME 和 m1cke」时，解析完 AME 再解析 m1cke，AME 的 id 就被冲掉了，
       派发出去的子 agent 会拿到同一个 id —— 两个玩家查成同一个人。
       所以另存一个 players 列表（按 id 去重），`account_id` 保留作单玩家兼容。
    """
    if shared_state is None or not account_id:
        return
    facts = shared_state.setdefault("facts", {})
    facts["account_id"] = account_id            # 兼容：最后一次解析的那个
    players = facts.setdefault("players", [])
    if all(aid != account_id for _, aid in players):
        players.append([label or str(account_id), account_id])


def _resolve_aid(arg: str) -> Optional[int]:
    """工具参数 → account_id。解析不出来时**按昵称去职业选手库兜一次**。

    为什么要这一层：模型偶尔会跳过 resolve_player，直接把 "Miracle-" 丢给
    player_overview。严格解析会让这次调用失败，它再重试一轮——白花一次 LLM 往返。
    这里兜住，代价只是一次本地列表遍历（职业库已在缓存里）。
    """
    aid = od.to_account_id(arg)
    if aid:
        return aid
    r = od.resolve_player(str(arg or "").strip())
    return r.get("account_id")


def _fmt_candidate(c: dict) -> str:
    """一条候选渲染成一行。带上队伍和职业 ID，用户才好确认是哪一个。"""
    bits = [f"account_id={c['account_id']}"]
    if c.get("name"):
        bits.append(f"职业ID={c['name']}")
    if c.get("personaname"):
        bits.append(f"游戏昵称={c['personaname']}")
    if c.get("team"):
        bits.append(f"队伍={c['team']}")
    if c.get("country"):
        bits.append(f"国家={c['country']}")
    if c.get("is_pro"):
        bits.append("【职业选手】")
    elif c.get("source") == "search":
        bits.append("【职业库未收录】")
    return "  " + "  ".join(bits)


def resolve_player(query: str, shared_state: dict = None) -> str:
    r = od.resolve_player(query)
    if r.get("error"):
        return f"未找到玩家：{r['error']}"

    if r.get("account_id"):
        # 先把 label 算出来（职业 ID 优先，其次昵称），_remember 要用它区分多个玩家
        hit = next((c for c in (r.get("candidates") or [])
                    if c["account_id"] == r["account_id"]), None)
        label = ((hit or {}).get("name") or (hit or {}).get("personaname")
                 or str(query or "").strip())
        _remember(shared_state, r["account_id"], label)

        # 把「这个 id 是怎么来的」说清楚，模型才知道能不能信
        head = ""
        if hit and hit.get("source") == "pro":
            head = (f"（职业选手库命中：职业ID {hit['name'] or '?'}"
                    + (f"，队伍 {hit['team']}" if hit.get("team") else "")
                    + "）\n")

        # 资料接口失败不该让整次查询作废：id 已经确定了，后续工具可以直接用。
        # 这条链路单次成功率只有三到五成，把「确定身份」和「取资料」绑死太脆。
        try:
            p = od.player_profile(r["account_id"])
        except Exception as e:
            logger.warning(f"取玩家资料失败 {r['account_id']}: {e}")
            return (head + f"已确定 account_id = {r['account_id']}\n"
                    f"（玩家资料暂时取不到：{type(e).__name__}。"
                    f"这个 id 是可靠的，可以直接用它查战绩和英雄池。）")

        tail = ""
        if not p["has_data"]:
            tail = ("\n⚠️ 该账号没有公开比赛数据（可能关闭了「公开比赛数据」隐私开关），"
                    "后续战绩类查询会返回空。")
        return (head
                + f"已确定玩家：{p['personaname'] or '(无昵称)'}\n"
                f"account_id = {r['account_id']}\n"
                f"段位：{od.rank_text(p['rank_tier'])}"
                + (f"\n天梯名次：第 {p['leaderboard_rank']} 名" if p["leaderboard_rank"] else "")
                + tail)

    # 多个候选：列出来让上层（模型）问用户，不要自己猜
    lines = []
    if r.get("matched_by") == "search_ambiguous":
        if r.get("pro_unavailable"):
            lines.append("职业选手库这次没取到（网络超时），所以没能按职业 ID 匹配。"
                         f"全站搜索找到 {len(r['candidates'])} 个同名玩家，无法判断是哪一个。")
        else:
            lines.append(f"职业选手库里没有「{query}」这个职业 ID。全站搜索找到 "
                         f"{len(r['candidates'])} 个同名玩家，但**无法判断是哪一个**"
                         "（职业库不收退役/改名选手，所以这些人里可能有你找的那位，"
                         "也可能全是普通玩家）。")
        lines.append("请让用户补一个 account_id 或 SteamID64，不要从下面挑一个当答案：")
    else:
        lines.append("职业选手库匹配到多个，请让用户确认是哪一个（把 account_id 交给后续工具）：")
    for c in r["candidates"]:
        lines.append(_fmt_candidate(c))
    if r.get("matched_by") != "search_ambiguous":
        lines.append("提示：用户能给 SteamID64 或 32 位 account_id 时，直接用它最准。")
    return "\n".join(lines)


# ── 工具 2：玩家概览 ──────────────────────────────────────────────────────────

def player_overview(arg: str, shared_state: dict = None) -> str:
    parts = _split_args(arg)
    if not parts:
        return "错误：需要 account_id"
    aid = _resolve_aid(parts[0])
    if not aid:
        return (f"错误：{parts[0]!r} 既不是合法 account_id，"
                "也没在职业选手库里匹配到。请先用 resolve_player 确认玩家。")

    _remember(shared_state, aid)
    p = od.player_profile(aid)
    if not p["has_data"]:
        return (f"account_id {aid} 没有公开数据。可能原因："
                "① 玩家关闭了「公开比赛数据」隐私开关；② 该账号从未被 OpenDota 收录。"
                "不要编造这个玩家的数据。")

    hs = _heroes()
    pool = [h for h in od.player_heroes(aid) if h["games"] > 0]
    total_games = sum(h["games"] for h in pool)
    total_win = sum(h["win"] for h in pool)
    wl = od.player_wl(aid)

    lines = [f"【玩家】{p['personaname'] or '(无昵称)'}（account_id {aid}）",
             f"段位：{od.rank_text(p['rank_tier'])}"]
    if p["leaderboard_rank"]:
        lines.append(f"天梯名次：第 {p['leaderboard_rank']} 名")
    if p["mmr_estimate"]:
        lines.append(f"MMR 估算：约 {p['mmr_estimate']}（OpenDota 推测值，不是官方精确分）")
    lines.append(f"总场次：{total_games}，胜 {total_win}，"
                 f"总胜率 {round(total_win / total_games * 100, 2) if total_games else '—'}%")
    if wl:
        lines.append(f"接口口径的胜负（/wl）：胜 {wl.get('win', 0)} / 负 {wl.get('lose', 0)}")
    lines.append(f"玩过的英雄数：{len(pool)}")

    rm = od.recent_matches(aid, 10)
    if rm:
        lines.append("")
        lines.append("近 10 场：")
        rows = []
        for m in rm:
            rows.append([hs.get(m["hero_id"], {}).get("name", m["hero_id"]),
                         "胜" if m["win"] else "负",
                         f"{m['kills']}/{m['deaths']}/{m['assists']}",
                         m["gpm"], m["duration_min"]])
        lines.append(_fmt_table(["英雄", "结果", "K/D/A", "GPM", "时长min"], rows, [18, 4, 10, 5, 7]))
        wins = sum(1 for m in rm if m["win"])
        lines.append(f"近 {len(rm)} 场战绩：{wins} 胜 {len(rm) - wins} 负"
                     f"（胜率 {round(wins / len(rm) * 100)}%）")
    else:
        lines.append("近期对局：无（可能是隐私设置或未被收录）")
    return "\n".join(lines)


# ── 工具 3：常玩英雄 ──────────────────────────────────────────────────────────

def player_heroes(arg: str, shared_state: dict = None) -> str:
    parts = _split_args(arg)
    if not parts:
        return "错误：需要 account_id"
    aid = _resolve_aid(parts[0])
    if not aid:
        return (f"错误：{parts[0]!r} 既不是合法 account_id，"
                "也没在职业选手库里匹配到。请先用 resolve_player 确认玩家。")
    top_n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 10
    _remember(shared_state, aid)

    hs = _heroes()
    pool = [h for h in od.player_heroes(aid) if h["games"] > 0]
    if not pool:
        return f"account_id {aid} 没有英雄数据（隐私设置或未被收录），不要编造。"

    total = sum(h["games"] for h in pool)
    rows = []
    for h in pool[:top_n]:
        g = hs.get(h["hero_id"], {})
        rows.append([g.get("name", h["hero_id"]), h["games"],
                     f"{round(h['games'] / total * 100, 1)}%",
                     h["win"], f"{h['winrate']}%",
                     f"{g.get('winrate')}%" if g.get("winrate") else "—"])
    out = [f"account_id {aid} 的常玩英雄（共 {len(pool)} 个，总 {total} 场，按场次排序，显示前 {min(top_n, len(pool))} 个）：",
           _fmt_table(["英雄", "场次", "占比", "胜", "个人胜率", "版本胜率"], rows,
                      [18, 5, 6, 4, 9, 9])]
    if len(pool) > top_n:
        out.append(f"（还有 {len(pool) - top_n} 个英雄未显示，需要更多可以调大 top_n）")
    return "\n".join(out)


# ── 工具 4：全英雄版本胜率 ────────────────────────────────────────────────────

def global_hero_winrates(arg: str, shared_state: dict = None) -> str:
    parts = _split_args(arg)
    bracket = int(parts[0]) if parts and parts[0].isdigit() else 0
    if bracket and not 1 <= bracket <= 8:
        return "错误：bracket 只能是 1-8（1 最低分段，8 最高），或省略表示总体"

    hs = od.hero_stats(bracket)
    pool = [h for h in hs.values() if h["pick"] >= MIN_GLOBAL_PICK and h["winrate"]]
    if not pool:
        return "没拿到版本数据"

    pool.sort(key=lambda x: -x["winrate"])
    label = f"分档 {bracket}" if bracket else "总体（所有分段）"
    rows = [[h["name"], f"{h['winrate']}%", h["pick"]] for h in pool[:15]]
    rows += [["…", "…", "…"]]
    rows += [[h["name"], f"{h['winrate']}%", h["pick"]] for h in pool[-5:]]
    avg = round(sum(h["winrate"] for h in pool) / len(pool), 2)
    return "\n".join([
        f"版本英雄胜率榜（{label}，出场 ≥{MIN_GLOBAL_PICK} 的英雄共 {len(pool)} 个，平均 {avg}%）：",
        _fmt_table(["英雄", "胜率", "出场数"], rows, [18, 7, 8]),
        "说明：这是全局玩家数据，不是某个人的战绩。用它判断「版本强弱」。",
    ])


# ── 工具 5：克制关系 ──────────────────────────────────────────────────────────

# 对位数据的样本阈值，必须和 opendota.hero_matchups 里的过滤一致，
# 否则会出现「标题写 ≥50 场、实际按 20 场筛」的自相矛盾
MIN_MATCHUP_GAMES = 20


def hero_counters(arg: str, shared_state: dict = None) -> str:
    hid = find_hero(arg)
    if not hid:
        return f"没找到英雄 {arg!r}，请用英文名（如 Anti-Mage）或 hero_id"
    mu = od.hero_matchups(hid)
    if not mu:
        return f"{_hero_name(hid)} 没有足够的对局数据"

    name = _hero_name(hid)
    best = sorted(mu, key=lambda x: -x["winrate"])[:5]
    worst = sorted(mu, key=lambda x: x["winrate"])[:5]
    return "\n".join([
        f"{name} 的全局对位胜率（样本 ≥{MIN_MATCHUP_GAMES} 场，共 {len(mu)} 个对手）：",
        "最克制的对手（打他们胜率高）：",
        _fmt_table(["对手", "胜率", "场次"], [[x["name"], f"{x['winrate']}%", x["games"]] for x in best], [18, 7, 6]),
        "最怕的对手（打他们胜率低）：",
        _fmt_table(["对手", "胜率", "场次"], [[x["name"], f"{x['winrate']}%", x["games"]] for x in worst], [18, 7, 6]),
        "说明：这是全局对位数据，不代表某位玩家的个人对位表现。",
    ])


# ── 工具 6：英雄推荐 ──────────────────────────────────────────────────────────

def recommend_heroes(arg: str, shared_state: dict = None) -> str:
    """
    综合「玩家个人胜率」和「版本全局胜率」打分。

    为什么用贝叶斯收缩而不是直接排个人胜率：
      只打 2 场 2 胜的英雄胜率是 100%，直接排它会把「运气」当「擅长」。
      收缩公式 (win + K·g_wr) / (games + K) 在样本少时向版本胜率靠拢，
      样本多了才相信个人数据。K=5 表示「5 场之前主要看版本，之后逐渐看个人」。
    """
    parts = _split_args(arg)
    if not parts:
        return "错误：需要 account_id"
    aid = _resolve_aid(parts[0])
    if not aid:
        return (f"错误：{parts[0]!r} 既不是合法 account_id，"
                "也没在职业选手库里匹配到。请先用 resolve_player 确认玩家。")
    min_games = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 3
    _remember(shared_state, aid)

    hs = _heroes()
    pool = [h for h in od.player_heroes(aid) if h["games"] > 0]
    if not pool:
        return f"account_id {aid} 没有英雄数据，无法推荐。不要编造。"

    scored = []
    for h in pool:
        g = hs.get(h["hero_id"]) or {}
        g_wr = g.get("winrate")
        if not g_wr or (g.get("pick") or 0) < MIN_GLOBAL_PICK:
            continue                                  # 版本数据不可靠的英雄不参与
        g_frac = g_wr / 100
        adj = (h["win"] + SHRINK_K * g_frac) / (h["games"] + SHRINK_K)
        scored.append({
            "name": g["name"], "games": h["games"], "win": h["win"],
            "personal_wr": h["winrate"], "global_wr": g_wr,
            "score": round(adj * 100, 2),
            "edge": round((adj - g_frac) * 100, 2),
            "roles": g.get("roles") or [],
        })

    if not scored:
        return "版本数据缺失，无法计算推荐分"

    reliable = [s for s in scored if s["games"] >= min_games]
    reliable.sort(key=lambda x: -x["score"])
    rows = [[s["name"], s["games"], f"{s['personal_wr']}%", f"{s['global_wr']}%",
             f"{s['score']}%", f"{'+' if s['edge'] >= 0 else ''}{s['edge']}"] for s in reliable[:10]]

    out = [f"account_id {aid} 的英雄推荐（场次 ≥{min_games} 的英雄 {len(reliable)} 个）",
           "打分 = 个人胜率向版本胜率收缩后的期望胜率（样本越少越靠近版本值）：",
           _fmt_table(["英雄", "场次", "个人胜率", "版本胜率", "综合分", "相对版本"], rows,
                      [18, 5, 9, 9, 7, 9])]

    # 「值得练」= 版本强势榜前列里玩家还没怎么玩过的英雄。
    # 不能反过来筛（玩家玩过的英雄里挑版本胜率高的）——那只是把「练过一点」说成「该练」。
    played_games = {h["hero_id"]: h["games"] for h in pool}
    version_top = sorted(
        [h for h in hs.values() if h.get("winrate") and (h.get("pick") or 0) >= MIN_GLOBAL_PICK],
        key=lambda x: -x["winrate"])[:15]
    cand = [(h["name"], played_games.get(h["hero_id"], 0), h["winrate"])
            for h in version_top if played_games.get(h["hero_id"], 0) < min_games]
    if cand:
        out.append("")
        out.append(f"版本前 15 名里你还没练起来的（场次 <{min_games}，可以考虑练）：")
        out.append(_fmt_table(["英雄", "你的场次", "版本胜率"], cand[:5], [18, 8, 9]))

    out.append("")
    out.append("注意：综合分高不等于一定赢，它衡量的是「你玩这个英雄的期望胜率」。"
               "还要结合阵容搭配与对位（可用 hero_counters 查克制关系）。")
    return "\n".join(out)

"""
OpenDota API 客户端（零第三方依赖，标准库 urllib）。

为什么这一层要单独写，而不是在工具里直接 urlopen：
  1. **网络不稳定**——实测这台机器对 api.opendota.com 的 TLS 握手经常超时/被重置，
     同一个请求第 2~4 次才成功是常态。重试必须收敛在一个地方。
  2. **限速 60 次/分**——3 个子 agent 并行时很容易同时打同一批接口，
     没有缓存和并发去重就会瞬间撞限速。
  3. **heroStats 有 163KB**——每次都拉一遍既慢又浪费额度，必须缓存。

三个关键处理：
  - 重试：4 次，退避 0.8/1.6/2.4s；429 按 Retry-After 等
  - 缓存：磁盘 JSON + 按接口设 TTL（版本数据 1h，玩家数据 10min）
  - 去重：同一 key 并发只发一次请求（3 个子 agent 同时要 heroStats 时只打 1 次）
"""
import gzip
import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

BASE = "https://api.opendota.com/api"
CACHE_DIR = Path(__file__).parent.parent / "outputs" / "cache"
USER_AGENT = "dota2-qa/0.1 (educational project)"

# 单次 api_get 的总时长上限（秒），重试和退避都算在里面。
# 实测这条链路（本机 → 本地代理 → Cloudflare → OpenDota）单次成功率只有 1/3 左右，
# TLS 握手本身就要 1~7s，所以 timeout 不能给 10s 那么紧，重试次数也得给够。
TOTAL_BUDGET = 50

# 按路径前缀设 TTL（秒）。版本数据变得慢，玩家数据变得快。
# 顺序敏感：先匹配到的先用。
TTL_RULES = [
    ("/proPlayers", 43200),     # 职业选手库，12 小时。名单变得慢，但 payload 很大
    ("/heroStats", 3600),
    # 注意这里**不能带尾斜杠**。原来写成 "/heroes/" 只匹配 /heroes/{id}/matchups，
    # 匹配不到 /heroes 本身，于是英雄 id→名字的映射表落到默认 300 秒 TTL，
    # 每 5 分钟就过期、又要在这条烂链路上重拉一次。不带斜杠就同时覆盖两者。
    ("/heroes", 21600),         # 英雄列表 + 克制关系，6 小时
    ("/players/", 600),         # 玩家资料/英雄池/战绩，10 分钟
    ("/search", 3600),
]

_rate = {"minute": None, "day": None, "ts": 0.0}
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


# ── 缓存 ──────────────────────────────────────────────────────────────────────

def _ttl_for(path: str) -> int:
    for prefix, ttl in TTL_RULES:
        if path.startswith(prefix):
            return ttl
    return 300


def _cache_path(path: str, params: dict) -> Path:
    # 用哈希当文件名：路径里有 / 和 ? 不能直接当文件名，而中文/超长路径在 Windows 上也会出问题
    raw = path + "?" + urllib.parse.urlencode(sorted((params or {}).items()))
    return CACHE_DIR / (hashlib.md5(raw.encode()).hexdigest() + ".json")


def _cache_read(path: str, params: dict):
    p = _cache_path(path, params)
    if not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if time.time() - obj.get("_ts", 0) > _ttl_for(path):
        return None
    return obj.get("data")


def _cache_write(path: str, params: dict, data) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = _cache_path(path, params)
    p.write_text(json.dumps({"path": path, "params": params, "_ts": time.time(), "data": data},
                            ensure_ascii=False), encoding="utf-8")


def _lock_for(path: str, params: dict) -> threading.Lock:
    key = _cache_path(path, params).name
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


# ── HTTP ──────────────────────────────────────────────────────────────────────

def _request(path: str, params: dict, timeout: int, tries: int, deadline: float = 0.0):
    """真正发请求。返回 (data, attempts)。失败抛最后一次异常。

    deadline 是「这次 api_get 最晚什么时候必须收手」的时间戳。
    为什么要它：urllib 的 timeout 是**单次 socket 操作**的超时，不是整个请求的。
    实测撞到慢响应时，读 body 会一次次各耗 15s，4 次重试加上退避就是 65s 起步——
    用户对着页面干等一分多钟，比直接报错差得多。有了 deadline 就只花一个预算。
    """
    qs = ("?" + urllib.parse.urlencode(params)) if params else ""
    url = BASE + path + qs
    last = None
    for i in range(tries):
        if deadline and time.time() > deadline:
            logger.warning(f"总预算用尽，放弃 {path}（已试 {i} 次）")
            break
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
                # 一定要压。`/heroStats` 原始响应 163KB，这条链路又慢又爱中途卡住，
                # 不开 gzip 时读 body 经常 stall 超过 socket 超时直接失败；
                # 压完只剩二十几 KB，通过率高得多。urllib 不会自动解压，得自己 gunzip。
                "Accept-Encoding": "gzip",
            })
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    try:
                        raw = gzip.decompress(raw)
                    except OSError as e:
                        logger.warning(f"gzip 解压失败，按原文处理：{e}")
                # 限速余量记下来，供工具层提示模型「快没额度了」
                for hk, field in (("X-Rate-Limit-Remaining-Minute", "minute"),
                                  ("X-Rate-Limit-Remaining-Day", "day")):
                    v = resp.headers.get(hk)
                    if v and v.isdigit():
                        _rate[field] = int(v)
                _rate["ts"] = time.time()
                return json.loads(raw), i + 1
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 429:
                # 撞限速不要盲目重试：按服务端说的等
                wait = 5
                ra = e.headers.get("Retry-After")
                if ra and ra.isdigit():
                    wait = min(int(ra), 30)
                logger.warning(f"限速 429，等 {wait}s：{path}")
                time.sleep(wait)
            elif e.code == 403:
                # OpenDota 在 Cloudflare 后面，实测会**间歇性**返回 403，
                # 同一秒重试就能过。所以 403 在这里不等于「没权限」，
                # 而是「这次被挡了」，必须重试。把它当 4xx 直接抛出是错的。
                logger.info(f"403（疑似 Cloudflare 瞬时拦截），重试：{path}")
                time.sleep(1.2 * (i + 1))
            elif e.code in (500, 502, 503, 504):
                time.sleep(0.8 * (i + 1))
            else:
                raise          # 真正的 4xx（路径写错、参数非法）重试也没用
        except Exception as e:      # 握手超时、连接重置、RemoteDisconnected 都在这
            last = e
            time.sleep(0.8 * (i + 1))
    if last is None:
        raise TimeoutError(f"{path} 超出总时长预算 {TOTAL_BUDGET}s，未取到数据")
    raise last


def api_get(path: str, params: dict = None, *, timeout: int = 12,
            tries: int = 6, use_cache: bool = True, budget: int | None = None):
    """带缓存 + 并发去重 + 重试的 GET。

    timeout 取 12s 是权衡出来的：成功时 TLS 握手实测 1.3~7.1s，12s 够；
    而失败几乎都是「握手卡死」，单次耗满 timeout。把单次压短，同样的总预算
    就能多试几次——链路成功率只有三到五成，重试次数比单次耐心更值钱。

    budget 覆盖总时长上限。默认用 TOTAL_BUDGET，但大接口（/proPlayers 有 5MB+）
    在后台预热时可以给更长的耐心——反正不挡用户。
    """
    params = params or {}
    deadline = time.time() + (TOTAL_BUDGET if budget is None else budget)

    if use_cache:
        hit = _cache_read(path, params)
        if hit is not None:
            return hit

    # 同一个 key 只允许一个线程真的去打接口，其余等它写缓存
    with _lock_for(path, params):
        if use_cache:
            hit = _cache_read(path, params)     # 拿到锁后再查一次：可能刚被别人填了
            if hit is not None:
                return hit
        data, attempts = _request(path, params, timeout, tries, deadline)
        if use_cache and data is not None:
            try:
                _cache_write(path, params, data)
            except OSError as e:
                logger.warning(f"缓存写入失败 {path}: {e}")
        if attempts > 1:
            logger.info(f"{path} 第 {attempts} 次才成功")
        return data


def warmup(paths: list[str] | None = None) -> dict:
    """服务启动时预热缓存（best-effort，失败不影响服务）。

    为什么要预热：这条链路单次成功率只有三到五成，冷启动的第一个用户问题
    可能要等好几轮重试。把版本数据（/heroStats、/heroes）和职业选手库
    在启动时就拉好，用户第一次提问就能直接命中缓存，体验差别很大。
    """
    paths = paths or ["/heroes", "/heroStats", "/proPlayers"]
    out = {}
    for p in paths:
        # 大接口（/proPlayers 有 5MB+）单次成功率很低，但 12 小时才过期一次，
        # 值得在后台**反复磨几轮**——反正这是 daemon 线程，不挡任何用户请求。
        # 小接口一轮就够，失败也能快速返回。
        big = p == "/proPlayers"
        rounds = 3 if big else 1
        t0 = time.time()
        last_err = None
        for rnd in range(rounds):
            try:
                data = api_get(p,
                               timeout=25 if big else 12,
                               tries=4 if big else 6,
                               budget=120 if big else TOTAL_BUDGET)
                n = len(data) if isinstance(data, (list, dict)) else 0
                out[p] = {"ok": True, "items": n,
                          "sec": round(time.time() - t0, 1), "rounds": rnd + 1}
                logger.info(f"预热 {p} 成功（{n} 条，{out[p]['sec']}s，第 {rnd + 1} 轮）")
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:80]}"
                logger.warning(f"预热 {p} 第 {rnd + 1}/{rounds} 轮失败：{last_err}")
        else:
            out[p] = {"ok": False, "error": last_err, "rounds": rounds}
            logger.warning(f"预热 {p} 失败（不影响启动，查询时会再试）：{last_err}")
    return out


def rate_limit() -> dict:
    return dict(_rate)


def clear_cache() -> int:
    if not CACHE_DIR.is_dir():
        return 0
    n = 0
    for p in CACHE_DIR.glob("*.json"):
        p.unlink(missing_ok=True)
        n += 1
    return n


# ── 业务封装 ──────────────────────────────────────────────────────────────────

STEAM64_BASE = 76561197960265728


def to_account_id(value) -> int | None:
    """
    把用户给的各种 id 归一成 32 位 account_id。

    为什么放在这一层：模型经常把 SteamID64（7656119...）和 account_id 搞混，
    差一个数量级就是另一个人。归一错了比查不到更糟。

    为什么用正则抽数字而不是 isdigit 判断：
      实测模型会在参数后面顺带写「（等待工具返回打分表）」这类废话，
      严格 isdigit 会让整次调用失败，然后它再重试一次——白花一轮 LLM 调用。
      这里直接把第一串 5 位以上的数字抽出来。
    """
    s = str(value or "").strip()
    m = re.search(r"\d{5,}", s)
    if not m:
        return None
    n = int(m.group())
    if n > STEAM64_BASE:                 # SteamID64
        return n - STEAM64_BASE
    if 0 < n < 2 ** 32:                  # 已经是 account_id
        return n
    return None


def hero_stats(bracket: int = 0) -> dict:
    """
    全英雄版本数据。bracket=0 用总体 pub 数据，1-8 用分档数据。

    返回 {hero_id: {name, pick, win, winrate, roles, primary_attr}}
    ⚠️ 接口给的是**次数不是比率**（pub_pick / pub_win 都是计数），
       胜率必须自己除。这一点文档里没写清楚，很容易直接拿 pub_win 当胜率用。
    """
    raw = api_get("/heroStats")
    out = {}
    for h in raw:
        if bracket and 1 <= bracket <= 8:
            pick = h.get(f"{bracket}_pick") or 0
            win = h.get(f"{bracket}_win") or 0
        else:
            pick = h.get("pub_pick") or 0
            win = h.get("pub_win") or 0
        out[h["id"]] = {
            "hero_id": h["id"],
            "name": h.get("localized_name") or h.get("name") or str(h["id"]),
            "pick": pick,
            "win": win,
            "winrate": round(win / pick * 100, 2) if pick else None,
            "roles": h.get("roles") or [],
            "primary_attr": h.get("primary_attr") or "",
            "pro_pick": h.get("pro_pick") or 0,
            "pro_win": h.get("pro_win") or 0,
        }
    return out


def pro_players(*, budget: int | None = None, timeout: int | None = None,
                tries: int | None = None) -> list[dict]:
    """职业选手库（/proPlayers），返回精简后的列表。失败会抛异常（由调用方决定怎么办）。

    ⚠️ 这个接口有 5,790 条，但 `is_pro` 为真的只有 476 条——里面混了大量只注册过
       职业身份的业余玩家。所以 is_pro 只做**排序加权**，不做硬过滤，
       否则会把 is_pro 未标记的现役选手一起筛掉（实测 Nigma 队里就有）。

    ⚠️ 字段陷阱：`personaname` 是**当前游戏昵称，随时会改**；`name` 才是稳定的职业 ID。
       实测真正的 Miracle-（account_id 105248644）其 personaname 是 "SawagedBlind"，
       name 才是 "Miracle-"。只按昵称搜根本搜不到他——这正是原来那版
       返回 5 个匿名 account_id 的根因。

    ⚠️ 这个响应有 5MB+，是全部接口里最难拉下来的一个。所以 budget/timeout 可调：
       用户查询路径给短耐心（拉不到就降级），后台预热给长耐心（反正不挡人）。
    """
    kw = {}
    if budget is not None:
        kw["budget"] = budget
    if timeout is not None:
        kw["timeout"] = timeout
    if tries is not None:
        kw["tries"] = tries
    raw = api_get("/proPlayers", **kw) or []
    out = []
    for p in raw:
        aid = p.get("account_id")
        if not aid:
            continue
        out.append({
            "account_id": aid,
            "name": p.get("name") or "",                # 职业 ID，稳定
            "personaname": p.get("personaname") or "",  # 游戏昵称，会改
            "team_name": p.get("team_name") or "",
            "team_tag": p.get("team_tag") or "",
            "country_code": p.get("country_code") or "",
            "is_pro": bool(p.get("is_pro")),
            "last_match_time": p.get("last_match_time") or 0,
        })
    return out


# 自动采纳的判定不再用「分数差」，而是用**语义**：
#   `name`（稳定职业 ID）精确命中，或查询词长度 ≥4 时前缀命中，且该候选是 is_pro。
#
# 为什么不用分数差：实测职业库里还有别的玩家 `name` 也叫 "Miracle-"（非职业），
# 分数只差 30，用门槛卡会把「Nigma Galaxy 的 Miracle-」也判成歧义，
# 又要用户在一堆候选里挑——而用户问的本来就是职业选手。
# 真正有区分度的不是分差，是「职业 ID 命中 + 确实是职业选手」。
_STRONG_PREFIX_MIN_LEN = 4


def _is_strong_name(name: str, q: str) -> bool:
    n = (name or "").lower()
    q = q.lower()
    if not n:
        return False
    return n == q or (len(q) >= _STRONG_PREFIX_MIN_LEN and n.startswith(q))


def _score_pro(p: dict, q: str) -> tuple[int, int]:
    """返回 (排序总分, 原始匹配质量)。

    分开两个数是有必要的：
      · **总分**用于排序，含 is_pro / 有队伍 的加分，让真职业选手冒头；
      · **原始匹配质量**用于判断「这次到底算不算命中了」。
    只看总分会被加分骗到——实测查 "ana" 时，一个叫 "Nanako-" 的选手靠
    「name 含 ana」+ 职业加分拿到 90 分，看上去像命中，其实完全是噪声。
    用原始质量卡一道闸（`_RELIABLE_RAW`），这种就进不了职业分支。
    """
    q = q.lower()
    allow_sub = len(q) >= 3
    raw = 0
    for field, weight in (("name", 100), ("personaname", 60)):
        v = (p.get(field) or "").lower()
        if not v:
            continue
        if v == q:
            s = weight
        elif field == "name" and len(q) >= _STRONG_PREFIX_MIN_LEN and v.startswith(q):
            s = 70                      # 职业 ID 前缀命中（用户常省掉尾部的 -）
        elif allow_sub and q in v:
            s = 40 if field == "name" else 30
        else:
            continue
        raw = max(raw, s)
    if not raw:
        return 0, 0
    total = raw
    if p.get("is_pro"):
        total += 30                     # 真·职业选手优先
    if p.get("team_name"):
        total += 10                     # 有队伍的比没队伍的更像现役
    return total, raw


# 低于这个原始质量就不进职业分支，直接走全站兜底。
# 60 的含义：`name` 精确(100)、`name` 前缀(70)、`personaname` 精确(60) 算命中；
# 纯子串(40/30) 不算——那是噪声。
_RELIABLE_RAW = 60


def resolve_player(query: str) -> dict:
    """
    account_id / SteamID64 / 昵称 → 玩家。

    解析顺序（**不给 ID 时优先在职业选手里找**）：
      1. 能当 ID 解析就直接用
      2. 职业选手库里按 name（稳定职业 ID）+ personaname 匹配
      3. 都没命中才退回全站 /search，并明确标注「不是职业选手」

    为什么不再一上来就 /search：那个接口只匹配游戏昵称，同名的一抓一大把
    （搜 "Miracle-" 返回 5 个匿名 account_id，没有一个是他本人），
    模型拿到这种结果只能让用户在一串数字里挑。职业库带队伍和职业 ID，
    消歧能力完全不同。
    """
    q = str(query or "").strip()
    if not q:
        return {"error": "没有提供玩家名或 ID"}

    aid = to_account_id(q)
    if aid:
        return {"account_id": aid, "matched_by": "id", "candidates": []}

    # ── 2. 职业选手优先 ──────────────────────────────────────────────────
    # 用户查询路径**只试一次、8 秒内拿不到就降级**。
    # 理由是分工：重试的责任交给后台预热（那边有 180s 耐心、反复磨），
    # 用户提问不该为了一个可能本来就没缓存的接口干等一分钟。
    # 缓存一旦被预热填上，这里就是纯内存命中，0 延迟。
    pro_unavailable = False
    try:
        pros = pro_players(budget=10, timeout=8, tries=1)
    except Exception as e:
        logger.warning(f"职业选手库取不到，降级到全站搜索：{type(e).__name__}: {e}")
        pros = []
        pro_unavailable = True

    scored = []
    for p in pros:
        total, raw = _score_pro(p, q)
        if total:
            scored.append((total, raw, p))
    # last_match_time 是 ISO 字符串（"2023-05-01T00:00:00.000Z"），不是时间戳。
    # ISO 字符串的字典序就等于时间序，所以两个键一起 reverse=True 就够了。
    scored.sort(key=lambda x: (x[0], str(x[2].get("last_match_time") or "")),
                reverse=True)

    # 闸门：第一名必须是可靠命中，否则说明只是「名字里恰好含这几个字母」的噪声，
    # 交给全站兜底，别拿一堆不相干的人让用户挑。
    if scored and scored[0][1] >= _RELIABLE_RAW:
        cands = [{"account_id": p["account_id"], "name": p["name"],
                  "personaname": p["personaname"], "team": p["team_name"],
                  "team_tag": p["team_tag"], "country": p["country_code"],
                  "is_pro": p["is_pro"], "score": total, "source": "pro"}
                 for total, _raw, p in scored[:8]]
        top = cands[0]
        # 只有一个候选，或「职业 ID 强命中且其中只有他一个真职业选手」→ 直接采纳。
        # 后者是关键：职业库里常有好几个同名玩家，但真职业选手通常只有一个。
        strong_pros = [c for c in cands
                       if c["is_pro"] and _is_strong_name(c["name"], q)]
        if len(cands) == 1 or (len(strong_pros) == 1 and strong_pros[0] is top):
            return {"account_id": top["account_id"], "matched_by": "pro",
                    "candidates": cands}
        return {"account_id": None, "matched_by": "pro_ambiguous", "candidates": cands}

    # ── 3. 全站兜底 ─────────────────────────────────────────────────────
    #
    # ⚠️ 这一段基本没法消歧，如实告知比假装能查更负责：
    #   · /search 返回 50 条，但 `similarity` 实测**全是 0.000**，排序等于没用；
    #   · 职业库本身也不完整——实测 ana(106809101)、iceiceice(84781372)
    #     都不在 /proPlayers 里（只收近期有数据且被标记为 pro 的）。
    #   所以这里只能把同名候选摆出来，明确告诉模型「别猜，去要 ID」。
    hits = api_get("/search", {"q": q}) or []
    cands = [{"account_id": h.get("account_id"), "name": "",
              "personaname": h.get("personaname") or "",
              "team": "", "team_tag": "", "country": "",
              "is_pro": False, "score": 0, "source": "search"}
             for h in hits[:5] if h.get("account_id")]
    if not cands:
        if pro_unavailable:
            return {"error": f"职业选手库暂时取不到（网络超时），全站搜索也没有「{q}」。"
                             "请稍后重试，或直接给 account_id。"}
        return {"error": f"职业选手库里没有「{q}」，全站搜索也没搜到"}
    if len(cands) == 1:
        return {"account_id": cands[0]["account_id"], "matched_by": "search",
                "candidates": cands, "pro_unavailable": pro_unavailable}
    return {"account_id": None, "matched_by": "search_ambiguous",
            "candidates": cands, "pro_unavailable": pro_unavailable}


def player_profile(account_id: int) -> dict:
    d = api_get(f"/players/{account_id}") or {}
    prof = d.get("profile") or {}
    return {
        "account_id": account_id,
        "personaname": prof.get("personaname") or "",
        "rank_tier": d.get("rank_tier"),
        "leaderboard_rank": d.get("leaderboard_rank"),
        "mmr_estimate": (d.get("mmr_estimate") or {}).get("estimate"),
        "avatar": prof.get("avatarfull") or "",
        "profile_uri": prof.get("profileurl") or "",
        # 隐私开关关掉时这些是空的，但 HTTP 仍是 200
        "has_data": bool(prof),
    }


RANK_MEDAL = {1: "先锋", 2: "卫士", 3: "十字军", 4: "执政官", 5: "传奇", 6: "万古", 7: "超凡", 8: "不朽"}


def rank_text(rank_tier) -> str:
    """rank_tier 是两位数字：十位=奖章等级，个位=星级。80 表示不朽。"""
    if not rank_tier:
        return "未知（未公开或未定级）"
    medal, star = divmod(int(rank_tier), 10)
    name = RANK_MEDAL.get(medal, f"等级{medal}")
    if medal == 8:
        return f"{name}（{rank_tier}）"
    return f"{name} {star} 星（{rank_tier}）"


def player_heroes(account_id: int) -> list[dict]:
    """
    玩家各英雄场次与胜率。返回按场次降序。
    against_* 是「对线/遭遇该英雄」的战绩，可用于玩家自己的克制关系。
    """
    raw = api_get(f"/players/{account_id}/heroes") or []
    out = []
    for h in raw:
        games = h.get("games") or 0
        win = h.get("win") or 0
        out.append({
            "hero_id": h.get("hero_id"),
            "games": games,
            "win": win,
            "loss": games - win,
            "winrate": round(win / games * 100, 2) if games else None,
            "against_games": h.get("against_games") or 0,
            "against_win": h.get("against_win") or 0,
            "last_played": h.get("last_played"),
        })
    return sorted(out, key=lambda x: -x["games"])


def recent_matches(account_id: int, limit: int = 20) -> list[dict]:
    raw = api_get(f"/players/{account_id}/recentMatches") or []
    out = []
    for m in raw[:limit]:
        # player_slot < 128 表示天辉方；radiant_win 是全场结果，两者异或才是这名玩家赢没赢
        radiant = (m.get("player_slot") or 0) < 128
        win = bool(m.get("radiant_win")) == radiant
        out.append({
            "match_id": m.get("match_id"),
            "hero_id": m.get("hero_id"),
            "win": win,
            "kills": m.get("kills") or 0,
            "deaths": m.get("deaths") or 0,
            "assists": m.get("assists") or 0,
            "gpm": m.get("gold_per_min") or 0,
            "xpm": m.get("xp_per_min") or 0,
            "duration_min": round((m.get("duration") or 0) / 60, 1),
            "start_time": m.get("start_time"),
            "lobby_type": m.get("lobby_type"),
        })
    return out


def player_wl(account_id: int, **filters) -> dict:
    params = {k: v for k, v in filters.items() if v not in (None, "")}
    return api_get(f"/players/{account_id}/wl", params) or {}


def hero_matchups(hero_id: int) -> list[dict]:
    """
    该英雄对各个英雄的胜率（全局），用于看它怕谁、克谁。

    样本阈值取 20 而不是 50：这个接口给的是**抽样**数据，不是全量。
    实测 Anti-Mage 对单个对手最多只有 74 场，用 50 当门槛会把 126 个对手筛到只剩 12 个，
    结论就变成「AM 只被 12 个英雄克制」——错得很离谱。20 场能保住 75~120 个对手。
    """
    raw = api_get(f"/heroes/{hero_id}/matchups") or []
    names = {k: v["name"] for k, v in hero_stats().items()}
    out = []
    for m in raw:
        gp = m.get("games_played") or 0
        wins = m.get("wins") or 0
        if gp < 20:          # 样本太小的对阵没有参考价值
            continue
        out.append({
            "hero_id": m.get("hero_id"),
            "name": names.get(m.get("hero_id"), str(m.get("hero_id"))),
            "games": gp,
            "winrate": round(wins / gp * 100, 2) if gp else None,
        })
    return out

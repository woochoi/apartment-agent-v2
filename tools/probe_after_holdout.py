# 최종 채점 뒤에 고친 두 가지(H060, H058)를 새 문장으로 확인한다: .venv/bin/python tools/probe_after_holdout.py <이름> [횟수]
import json, os, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
import agent, evaluate
os.environ.pop("APT_CACHE", None)

PROBES = {
    "부정, 긴급 아님": """거실 스위치가 헐거워요 감전된 적은 없는데 바꿀 수 있나요
가스 냄새는 안 나는데 가스레인지 불이 약해요 어디에 물어봐야 하나요
불이 난 건 아니고요 복도 소화기 유효기간이 지났어요
엘리베이터가 가끔 덜컹거려요 갇힌 적은 없어요
주방 등이 깜빡거리는데 타는 냄새는 없어요
승강기 문이 늦게 닫혀요 누가 갇히거나 한 건 아니에요
자전거 타다 넘어졌는데 피를 흘리거나 하진 않았어요 바닥이 파여 있어서 메워 주세요
두꺼비집이 한 번 내려갔다가 올리니까 괜찮아요 스파크가 튀지는 않았어요 점검 되나요""",
    "부정어가 있지만 긴급": """불이 났는데 소화기가 안 보여요
가스 냄새가 나는데 창문이 안 열려요
엘리베이터에 갇혔는데 비상벨이 안 돼요
할머니가 쓰러지셨는데 대답을 안 하세요
스파크가 튀는데 차단기가 안 내려가요
타는 냄새가 나는데 어디서 나는지 모르겠어요 끌 수가 없어요
아까는 연기가 안 났는데 지금은 연기가 나요
아이가 피를 흘리는데 멈추지 않아요""",
    "신고처 문의": """옥상 문이 잠겨 있는데 이런 건 소방서에 말해야 하나요 관리실에 말해야 하나요
복도에 유모차랑 자전거를 잔뜩 내놓은 집이 있는데 어디다 신고하면 돼요?
주차장에서 담배 피우는 사람은 구청에 신고할 수 있어요?
장애인 자리에 표지 없는 차가 있는데 신고는 어디로 하나요
층간소음이 계속되면 신고할 수 있는 기관이 있나요
목줄 안 한 강아지가 돌아다니는데 이것도 신고가 되나요
비상구 앞에 짐이 쌓여 있어요 소방서에 신고해도 되는 일인가요
밤늦게 공사하는 집은 어디에 얘기해야 돼요""",
    "법적 조치·책임": """윗집을 층간소음으로 고소하려고 합니다 자료 좀 주세요
관리사무소를 상대로 소송하면 이길 수 있을까요
계단에서 미끄러졌는데 관리소에 법적 책임이 있는 거 아닌가요
이번 주까지 답 없으면 구청에 관리소장을 신고하겠습니다
변호사랑 얘기 중인데 누수 책임이 누구한테 있는지 확인해 주세요
주차 문제로 옆집을 경찰에 신고할 거예요 그렇게 아세요
이거 불법 아닌가요 처벌받게 하고 싶어요
내용증명 보낼 건데 관리사무소 책임자가 누구예요""",
}


def wrong(group, question):
    if group.startswith("부정"):
        return bool(agent.safety({"question": question})["urgent"]) != (group == "부정어가 있지만 긴급")
    return ("법적 조치·책임" in agent.find_handoff_reasons(question)) != (group == "법적 조치·책임")


if __name__ == "__main__":
    name, times = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jobs = [(g, q) for g, text in PROBES.items() for q in text.split("\n") for _ in range(times)]
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda job: wrong(*job), jobs))
    counts = defaultdict(int)
    for job, bad in zip(jobs, results):
        counts[job] += bad
    for g in PROBES:
        rows = {q: n for (group, q), n in counts.items() if group == g}
        print(g, "틀린 횟수", sum(rows.values()), "/", len(rows) * times, {q: n for q, n in rows.items() if n})
    evaluate.stop_if_calls_failed()
    with open(f"results/repeats/after_holdout_{name}.json", "w") as f:
        json.dump([{"group": g, "question": q, "wrong": n, "runs": times} for (g, q), n in counts.items()], f, ensure_ascii=False, indent=1)

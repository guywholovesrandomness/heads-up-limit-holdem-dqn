import json
from pathlib import Path
import re
from statistics import mean

from PIL import Image as PILImage

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY_HEX = "172B42"
MUTED_HEX = "516171"
HEADER_BG_HEX = "EDF2F6"
SUBTLE_BG_HEX = "F7FAFC"
BORDER_HEX = "CAD4DC"
LINK_HEX = "215483"

NAVY_RGB = RGBColor(0x17, 0x2B, 0x42)
MUTED_RGB = RGBColor(0x51, 0x61, 0x71)
LINK_RGB = RGBColor(0x21, 0x54, 0x83)

RL_NAVY = colors.HexColor("#172B42")
RL_MUTED = colors.HexColor("#516171")
RL_HEADER_BG = colors.HexColor("#EDF2F6")
RL_SUBTLE_BG = colors.HexColor("#F7FAFC")
RL_BORDER = colors.HexColor("#CAD4DC")
RL_LINK = colors.HexColor("#215483")


def fmt_num(val, decimals=2, signed=False):
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(val).replace(".", ",")


def fmt_int(val):
    return f"{int(val):,}".replace(",", ".")


def fmt_pct(val, decimals=2):
    return f"{val * 100:.{decimals}f} %".replace(".", ",")


def fmt_lr(lr):
    if abs(lr - 1e-4) < 1e-9:
        return "1e-4"
    if abs(lr - 2e-4) < 1e-9:
        return "2e-4"
    return f"{lr:.0e}"


def load_all_data():
    w1 = json.loads(Path("ket_qua_tuan_1.json").read_text(encoding="utf-8"))
    w2 = json.loads(Path("ket_qua_tuan_2.json").read_text(encoding="utf-8"))
    w4 = json.loads(Path("ket_qua_tuan_4.json").read_text(encoding="utf-8"))
    tuning = json.loads(Path("logs/ket_qua_thu_nghiem_tham_so.json").read_text(encoding="utf-8"))
    fixed_log = json.loads(Path("logs/train_fixed.json").read_text(encoding="utf-8"))
    sp_log = json.loads(Path("logs/train_selfplay.json").read_text(encoding="utf-8"))
    return w1, w2, w4, tuning, fixed_log, sp_log


def build_report_data():
    w1, w2, w4, tuning, fixed_log, sp_log = load_all_data()

    w1_rows = []
    for m in w1["matches"]:
        w1_rows.append([
            m["agent"],
            m["opponent"],
            fmt_int(m["hands"]),
            fmt_num(m["bb_per_100_mean"], 2, signed=True),
            fmt_num(m["bb_per_100_sample_sd"], 2),
            fmt_pct(m["win_rate_mean"], 2),
        ])

    tuning_rows = []
    for r in tuning["results"]:
        p = r["params"]
        by_opp = r["final_val_by_opponent_bb_per_100"]
        q_type = "Double DQN" if p["double_dqn"] else "Standard DQN"
        tuning_rows.append([
            r["name"],
            p["pool_mode"],
            fmt_int(p["snapshot_interval"]),
            fmt_lr(p["lr"]),
            q_type,
            fmt_num(r["final_val_avg_bb_per_100"], 2, signed=True),
            fmt_num(r["final_val_min_bb_per_100"], 2, signed=True),
            fmt_num(by_opp["raise_first"], 1, signed=True),
        ])

    w2_rows = []
    for m in w2["dqn_fixed_vs_baselines"] + w2["dqn_selfplay_vs_baselines"] + [w2["head_to_head"]]:
        ar = m["action_rates"]
        action_str = (
            f"R {ar['raise']*100:.1f} / C {ar['call']*100:.1f} / "
            f"Ch {ar['check']*100:.1f} / F {ar['fold']*100:.1f}"
        ).replace(".", ",")
        w2_rows.append([
            m["agent"],
            m["opponent"],
            fmt_int(m["hands"]),
            fmt_num(m["bb_per_100_mean"], 2, signed=True),
            fmt_num(m["bb_per_100_sample_sd"], 2),
            fmt_pct(m["win_rate_mean"], 2),
            action_str,
        ])

    fx_w2 = {m["opponent"]: m for m in w2["dqn_fixed_vs_baselines"]}
    sp_w2 = {m["opponent"]: m for m in w2["dqn_selfplay_vs_baselines"]}
    h2h_w2 = w2["head_to_head"]
    fx_w2_avg = mean(fx_w2[o]["bb_per_100_mean"] for o in ("random", "check_call", "raise_first"))
    sp_w2_avg = mean(sp_w2[o]["bb_per_100_mean"] for o in ("random", "check_call", "raise_first"))

    opp_order = ["tight_passive", "tight_aggressive", "mixed_strength", "loose_passive", "loose_aggressive"]
    fx_w4 = {m["opponent"]: m for m in w4["dqn_fixed_vs_heldout"]["matches"]}
    sp_w4 = {m["opponent"]: m for m in w4["dqn_selfplay_vs_heldout"]["matches"]}
    rnd_w4 = {m["opponent"]: m for m in w4["baselines_vs_heldout"]["random"]["matches"]}
    cc_w4 = {m["opponent"]: m for m in w4["baselines_vs_heldout"]["check_call"]["matches"]}
    rf_w4 = {m["opponent"]: m for m in w4["baselines_vs_heldout"]["raise_first"]["matches"]}
    h2h_w4 = w4["head_to_head_heldout_seeds"]

    w4_main_rows = []
    for opp in opp_order:
        mf = fx_w4[opp]
        ms = sp_w4[opp]
        w4_main_rows.append([
            opp,
            f"{fmt_num(mf['bb_per_100_mean'], 2, signed=True)} ± {fmt_num(mf['bb_per_100_sample_sd'], 2)}",
            fmt_pct(mf["win_rate_mean"], 2),
            fmt_pct(mf["free_fold_rate"], 2),
            f"{fmt_num(ms['bb_per_100_mean'], 2, signed=True)} ± {fmt_num(ms['bb_per_100_sample_sd'], 2)}",
            fmt_pct(ms["win_rate_mean"], 2),
            fmt_pct(ms["free_fold_rate"], 2),
        ])

    fx_sum = w4["dqn_fixed_vs_heldout"]["summary"]
    sp_sum = w4["dqn_selfplay_vs_heldout"]["summary"]
    w4_main_rows.append([
        "Trung bình 5 đối thủ",
        fmt_num(fx_sum["avg_bb_per_100"], 2, signed=True),
        fmt_pct(fx_sum["avg_win_rate"], 2),
        fmt_pct(mean(fx_w4[o]["free_fold_rate"] for o in opp_order), 2),
        fmt_num(sp_sum["avg_bb_per_100"], 2, signed=True),
        fmt_pct(sp_sum["avg_win_rate"], 2),
        fmt_pct(mean(sp_w4[o]["free_fold_rate"] for o in opp_order), 2),
    ])

    w4_baseline_rows = []
    for label, mp, summ in [
        ("random", rnd_w4, w4["baselines_vs_heldout"]["random"]["summary"]),
        ("check_call", cc_w4, w4["baselines_vs_heldout"]["check_call"]["summary"]),
        ("raise_first", rf_w4, w4["baselines_vs_heldout"]["raise_first"]["summary"]),
        ("dqn_fixed", fx_w4, fx_sum),
        ("dqn_selfplay", sp_w4, sp_sum),
    ]:
        w4_baseline_rows.append([
            label,
            fmt_num(mp["tight_passive"]["bb_per_100_mean"], 1, signed=True),
            fmt_num(mp["tight_aggressive"]["bb_per_100_mean"], 1, signed=True),
            fmt_num(mp["mixed_strength"]["bb_per_100_mean"], 1, signed=True),
            fmt_num(mp["loose_passive"]["bb_per_100_mean"], 1, signed=True),
            fmt_num(mp["loose_aggressive"]["bb_per_100_mean"], 1, signed=True),
            fmt_num(summ["avg_bb_per_100"], 2, signed=True),
            fmt_num(summ["min_bb_per_100"], 2, signed=True),
        ])

    w4_action_rows = []
    for model_name, mp in (("dqn_fixed", fx_w4), ("dqn_selfplay", sp_w4)):
        avg_r = mean(mp[o]["action_rates"]["raise"] for o in opp_order)
        avg_c = mean(mp[o]["action_rates"]["call"] for o in opp_order)
        avg_ch = mean(mp[o]["action_rates"]["check"] for o in opp_order)
        avg_f = mean(mp[o]["action_rates"]["fold"] for o in opp_order)
        avg_ff = mean(mp[o]["free_fold_rate"] for o in opp_order)
        w4_action_rows.append([
            model_name,
            fmt_pct(avg_r, 1),
            fmt_pct(avg_c, 1),
            fmt_pct(avg_ch, 1),
            fmt_pct(avg_f, 1),
            fmt_pct(avg_ff, 2),
        ])

    plan_rows = [
        ["Tuần 1", "Thiết lập môi trường, kiểm thử luật, xây dựng baseline agents và bộ đánh giá ban đầu.", "Hoàn thành: HeadsUpLimitHoldem, 3 baseline agents, 9 unit test đạt, 18.000 ván đánh giá (ket_qua_tuan_1.json)."],
        ["Tuần 2", "Triển khai DQN có legal-action masking, huấn luyện mô hình cơ sở với fixed opponents.", "Hoàn thành: dqn_agent.py, train.py, models/dqn_fixed.pt (100.000 ván), bổ sung 8 unit test (tổng 17 test đạt)."],
        ["Tuần 3", "Triển khai self-play với frozen snapshot pool, tinh chỉnh hyperparameter và so sánh hai mô hình.", "Hoàn thành: 7 cấu hình tuning (350.000 ván), models/dqn_selfplay.pt (20 snapshot), 42.000 ván đánh giá (ket_qua_tuan_2.json)."],
        ["Tuần 4", "Đánh giá trên held-out opponents, hoàn thiện web simulator để người dùng chơi trực tiếp và báo cáo tổng kết.", "Hoàn thành: 5 held-out opponents, 156.000 ván kiểm thử trên tập seed riêng (ket_qua_tuan_4.json), web UI play_ui.py, tổng 25 unit test đạt và báo cáo hoàn chỉnh."],
    ]

    mdp_rows = [
        ["Observation", "Vectơ 72 phần tử nhị phân của RLCard: 52 bit đầu đánh dấu các lá bài đã quan sát (2 hole cards + 0/3/4/5 community cards), 20 bit sau mã hóa số lần raise (0..4) ở 4 vòng cược."],
        ["Action", "4 hành động rời rạc: call (0), raise (1), fold (2), check (3). Agent chỉ được chọn trong tập legal_actions do môi trường cung cấp."],
        ["Reward", "Bằng 0 ở mọi bước trung gian; cuối ván trả về số big blind thắng hoặc thua ròng (1 BB = 2 chip ảo). Tổng reward của hai người chơi luôn bằng 0."],
        ["Environment", "Heads-up Limit Texas Hold’em (2 người chơi): small blind = 1 chip, big blind = 2 chip; bước cược 2 chip ở preflop/flop và 4 chip ở turn/river; giới hạn tối đa 4 lần raise/vòng."],
    ]

    dqn_steps_rows = [
        ["Bước 1", "Khởi tạo trọng số online network θ ngẫu nhiên theo seed, sao chép sang target network θ<sup>−</sup> ← θ và khởi tạo replay buffer rỗng."],
        ["Bước 2", "Tại mỗi lượt của agent học, nhận observation s<sub>t</sub> cùng tập legal_actions A(s<sub>t</sub>); chọn hành động a<sub>t</sub> theo ε-greedy đã áp dụng legal-action masking."],
        ["Bước 3", "Thực thi a<sub>t</sub> trên môi trường; khi đến lượt quyết định kế tiếp của agent hoặc khi ván kết thúc, lưu bộ chuyển trạng thái (s<sub>t</sub>, a<sub>t</sub>, r<sub>t</sub>, s<sub>t+1</sub>, mask<sub>t+1</sub>, d<sub>t</sub>) vào replay buffer."],
        ["Bước 4", "Khi số mẫu đạt min_buffer_size và cứ sau mỗi train_every bước, rút ngẫu nhiên một mini-batch từ replay buffer."],
        ["Bước 5", "Tính TD target y<sub>i</sub> (theo công thức Standard DQN hoặc Double DQN có che hành động bất hợp lệ bằng mask<sub>t+1</sub>), tính Smooth L1 Loss giữa Q(s<sub>i</sub>, a<sub>i</sub>; θ) và y<sub>i</sub>, áp dụng gradient clipping rồi cập nhật θ bằng Adam."],
        ["Bước 6", "Sau mỗi target_update_every bước cập nhật gradient, đồng bộ trọng số target network θ<sup>−</sup> ← θ; giảm dần ε theo lịch tuyến tính."],
    ]

    arch_rows = [
        ["poker_env.py", "Lớp HeadsUpLimitHoldem tùy chỉnh trên RLCard 1.2.0: chỉnh thứ tự lượt heads-up, reset lịch sử raise đầu ván và báo lỗi ngay khi có hành động sai luật."],
        ["baselines.py", "Ba baseline agents của tuần 1: random, check_call, raise_first."],
        ["dqn_agent.py", "Cài đặt QNetwork (MLP 72→256→256→4), ReplayBuffer và DQNAgent hỗ trợ cả Standard DQN và Double DQN với legal-action masking."],
        ["train.py", "Vòng lặp huấn luyện hai chế độ fixed và selfplay cùng ngân sách 100.000 ván, lưu frozen snapshot định kỳ và xuất log JSON."],
        ["tune_selfplay.py", "Chạy song song 7 cấu hình hyperparameter cho self-play (50.000 ván/cấu hình, thẩm định trên validation seeds [101, 203])."],
        ["heldout_opponents.py", "Bộ 5 held-out opponents phân theo phong cách chơi Poker: tight_passive, tight_aggressive, loose_passive, loose_aggressive, mixed_strength."],
        ["evaluate.py / evaluate_models.py / evaluate_heldout.py", "Bộ đánh giá dùng paired deals (đổi vị trí ghế trên cùng bộ bài), tính BB/100, sample SD, win rate, phân bố hành động và tỷ lệ free-fold."],
        ["play_ui.py", "Web simulator chạy nội bộ bằng HTTP server chuẩn của Python và HTML/CSS/JS, cho phép người dùng chơi trực tiếp với AI và xem Q-values sau mỗi ván."],
        ["test_week1.py / test_dqn.py / test_week4.py", "25 automated unit test kiểm chứng luật chơi, legal-action masking, không rò rỉ thông tin ẩn, tính tái lập và giao diện HTTP API."],
    ]

    heldout_desc_rows = [
        ["tight_passive", "Phong cách chặt – thụ động (Rock/Nit): chỉ vào ván với bài mạnh (điểm Chen ≥ 0,40) và bài postflop tốt; ưu tiên check/call, chỉ raise khi cầm bài rất mạnh."],
        ["tight_aggressive", "Phong cách chặt – chủ động (TAG): chọn bài kỹ như tight_passive nhưng chủ động raise mạnh với bài tốt hoặc bài draw mạnh, sẵn sàng fold bài yếu khi gặp áp lực."],
        ["loose_passive", "Phong cách rộng – thụ động (Calling Station): chơi dải bài rộng, thường xuyên call để xem bài chung và chỉ fold khi gặp nhiều lần raise liên tiếp."],
        ["loose_aggressive", "Phong cách rộng – hung hăng (LAG): chơi dải bài rộng, raise thường xuyên với bài trung bình-khá và có tỷ lệ semi-bluff (cược hù dọa kèm khả năng cải thiện bài) theo seed."],
        ["mixed_strength", "Phong cách mixed strategy: ánh xạ sức mạnh bài và số lần raise hiện tại sang phân bố xác suất giữa raise / call-check / fold, khó bị khai thác bằng một phản xạ cố định."],
    ]

    hyper_rows = [
        ["Kiến trúc Q-network", "MLP 72 → 256 → 256 → 4 (hàm kích hoạt ReLU), khởi tạo trọng số theo seed độc lập"],
        ["Ngân sách huấn luyện", "100.000 ván/mô hình (seed 1001, hoán đổi ghế 0 và 1 luân phiên 50/50)"],
        ["Discount / Batch / Buffer", "γ = 0,99; batch_size = 128; ReplayBuffer = 100.000 mẫu; train_every = 4 bước"],
        ["Lịch ε-greedy", "Giảm tuyến tính từ 1,00 xuống 0,05 trong 150.000 bước quyết định"],
        ["Optimizer & Target Network", "Adam (lr = 1e-4), Smooth L1 Loss, grad_clip = 10,0; đồng bộ target mỗi 2.000 bước cập nhật"],
        ["Chế độ dqn_fixed", "Double DQN; mỗi ván chọn đều một đối thủ trong {random, check_call, raise_first}"],
        ["Chế độ dqn_selfplay", "Standard DQN (chọn từ tuning); pool_mode = mixed (50 % snapshot mới nhất + 50 % các snapshot cũ), lưu mỗi 5.000 ván (20 snapshot), giữ đối thủ cố định 250 ván/chặng, ε<sub>opp</sub> = 0,05"],
    ]

    seed_rows = [
        ["Huấn luyện chính thức", "1001", "100.000 ván/mô hình", "Huấn luyện dqn_fixed và dqn_selfplay trên cùng ngân sách."],
        ["Hyperparameter tuning", "2001", "50.000 ván × 7 cấu hình", "So sánh pool_mode, snapshot_interval, lr và loại TD target cho self-play."],
        ["Validation", "[101, 203]", "2.000 ván/đối thủ/mốc", "Theo dõi learning curve định kỳ và chọn cấu hình self-play tốt nhất."],
        ["Baseline test (Tuần 1–2)", "[11, 29, 47]", "6.000 ván/cặp", "Đánh giá 3 cặp baseline (18.000 ván) và 7 cặp DQN (42.000 ván)."],
        ["Held-out test (Tuần 4)", "[307, 409, 521]", "6.000 ván/cặp", "Đánh giá tổng quát hóa trước 5 held-out opponents + head-to-head (156.000 ván)."],
    ]

    test_rows = [
        ["test_week1.py", "9", "Chia bài, đặt blind, che hole cards đối thủ, legal_actions, thứ tự lượt heads-up, bước cược & giới hạn raise, reset lịch sử raise, kiểm tra 3 baseline và độ lặp lại của evaluate.py."],
        ["test_dqn.py", "8", "Legal-action masking khi suy luận/khám phá và khi tính TD target (Standard DQN & Double DQN), ReplayBuffer vòng, save/load & clone đóng băng, không truy cập thông tin ẩn, smoke test hai chế độ huấn luyện."],
        ["test_week4.py", "8", "Thứ tự sức mạnh bài preflop/postflop, 5 held-out opponents chỉ dùng raw_obs và không free-fold, tính tất định và khác biệt phong cách, PokerSession che bài đối thủ và chỉ mở Q-values sau ván, HTTP API roundtrip."],
        ["Tổng cộng", "25", "Toàn bộ 25/25 unit test đều đạt (python -m unittest -v)."],
    ]

    refs = [
        (
            "[1] Zha, D., Lai, K.-H., Cao, Y., Huang, S., Wei, R., Guo, J., và Hu, X. (2020). RLCard: A Platform for Reinforcement Learning in Card Games. IJCAI 2020, tr. 5264–5266. ",
            "https://doi.org/10.24963/ijcai.2020/764",
        ),
        (
            "[2] Mnih, V., Kavukcuoglu, K., Silver, D., và cộng sự (2015). Human-level control through deep reinforcement learning. Nature, 518, tr. 529–533. ",
            "https://doi.org/10.1038/nature14236",
        ),
        (
            "[3] van Hasselt, H., Guez, A., và Silver, D. (2016). Deep Reinforcement Learning with Double Q-learning. AAAI 2016, tr. 2094–2100. ",
            "https://doi.org/10.1609/aaai.v30i1.10295",
        ),
        (
            "[4] Heinrich, J., và Silver, D. (2016). Deep Reinforcement Learning from Self-Play in Imperfect-Information Games. arXiv:1603.01121. ",
            "https://arxiv.org/abs/1603.01121",
        ),
        (
            "[5] Sutton, R. S., và Barto, A. G. (2018). Reinforcement Learning: An Introduction (ấn bản lần 2). MIT Press. ",
            "http://incompleteideas.net/book/the-book-2nd.html",
        ),
        (
            "[6] RLCard Documentation. Games in RLCard, mục Limit Texas Hold’em. ",
            "https://rlcard.org/games.html#limit-texas-hold-em",
        ),
        (
            "[7] Poker Tournament Directors Association (TDA). TDA Rules, mục Button in Heads-up. ",
            "https://www.pokertda.com/poker-tda-rules/",
        ),
    ]

    return {
        "w1": w1,
        "w2": w2,
        "w4": w4,
        "tuning": tuning,
        "fixed_log": fixed_log,
        "sp_log": sp_log,
        "w1_rows": w1_rows,
        "tuning_rows": tuning_rows,
        "w2_rows": w2_rows,
        "w4_main_rows": w4_main_rows,
        "w4_baseline_rows": w4_baseline_rows,
        "w4_action_rows": w4_action_rows,
        "plan_rows": plan_rows,
        "mdp_rows": mdp_rows,
        "dqn_steps_rows": dqn_steps_rows,
        "arch_rows": arch_rows,
        "heldout_desc_rows": heldout_desc_rows,
        "hyper_rows": hyper_rows,
        "seed_rows": seed_rows,
        "test_rows": test_rows,
        "refs": refs,
        "fx_w2": fx_w2,
        "sp_w2": sp_w2,
        "h2h_w2": h2h_w2,
        "fx_w2_avg": fx_w2_avg,
        "sp_w2_avg": sp_w2_avg,
        "fx_w4": fx_w4,
        "sp_w4": sp_w4,
        "fx_sum": fx_sum,
        "sp_sum": sp_sum,
        "h2h_w4": h2h_w4,
    }


# ---------------- DOCX HELPERS ----------------

def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_hex=BORDER_HEX):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "bottom", "insideH"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "5")
        el.set(qn("w:color"), border_hex)
        borders.append(el)
    for side in ("left", "right", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "none")
        borders.append(el)
    tblPr.append(borders)


def mark_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))


def mark_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def add_hyperlink(paragraph, text, url):
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rPr.append(rFonts)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), LINK_HEX)
    rPr.append(color)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "20")
    rPr.append(sz)
    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_page_number_footer(section):
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    top = OxmlElement("w:top")
    top.set(qn("w:val"), "single")
    top.set(qn("w:sz"), "4")
    top.set(qn("w:space"), "4")
    top.set(qn("w:color"), BORDER_HEX)
    pBdr.append(top)
    pPr.append(pBdr)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rPr.append(rFonts)
    col = OxmlElement("w:color")
    col.set(qn("w:val"), MUTED_HEX)
    rPr.append(col)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "20")
    rPr.append(sz)
    r.append(rPr)
    fld.append(r)
    p._p.append(fld)


def style_run(run, size_pt=11.5, bold=False, italic=False, color=NAVY_RGB):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def add_chapter(doc, text, page_break=False):
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.space_before = Pt(14 if not page_break else 0)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size_pt=14.5, bold=True, color=NAVY_RGB)
    return p


def add_subhead(doc, text):
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size_pt=12.5, bold=True, color=NAVY_RGB)
    return p


RICH_TAG_RE = re.compile(r"(<(?:sub|sup)>.*?</(?:sub|sup)>)", re.DOTALL)


def add_rich_runs(paragraph, text, size_pt=11.5, bold=False, italic=False, color=NAVY_RGB):
    """Add text with native Word subscript/superscript runs parsed from <sub>/<sup> tags."""
    for token in RICH_TAG_RE.split(str(text)):
        if not token:
            continue
        if token.startswith("<sub>") and token.endswith("</sub>"):
            r = paragraph.add_run(token[5:-6])
            style_run(r, size_pt=size_pt, bold=bold, italic=italic, color=color)
            r.font.subscript = True
        elif token.startswith("<sup>") and token.endswith("</sup>"):
            r = paragraph.add_run(token[5:-6])
            style_run(r, size_pt=size_pt, bold=bold, italic=italic, color=color)
            r.font.superscript = True
        else:
            r = paragraph.add_run(token)
            style_run(r, size_pt=size_pt, bold=bold, italic=italic, color=color)


def add_body(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5.5)
    p.paragraph_format.line_spacing = 1.22
    add_rich_runs(p, text, size_pt=11.5, color=NAVY_RGB)
    return p


def add_bullet(doc, lead, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.7)
    p.paragraph_format.first_line_indent = Cm(-0.35)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.2
    r_dot = p.add_run("•  ")
    style_run(r_dot, size_pt=11.0, bold=True, color=LINK_RGB)
    if lead:
        r_lead = p.add_run(lead + ": ")
        style_run(r_lead, size_pt=11.2, bold=True, color=NAVY_RGB)
    add_rich_runs(p, text, size_pt=11.2, color=NAVY_RGB)
    return p


def equation_display_size_cm(eq_name, scale=0.80, max_width_cm=14.4, dpi=350.0):
    img_path = Path("figures/equations") / f"{eq_name}.png"
    with PILImage.open(img_path) as im:
        w_px, h_px = im.size
    w_cm = (w_px / dpi) * 2.54 * scale
    h_cm = (h_px / dpi) * 2.54 * scale
    if w_cm > max_width_cm:
        ratio = max_width_cm / w_cm
        w_cm *= ratio
        h_cm *= ratio
    return img_path, w_cm, h_cm


def add_equation_image(doc, eq_name):
    img_path, w_cm, _ = equation_display_size_cm(eq_name)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    p.add_run().add_picture(str(img_path), width=Cm(w_cm))
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    style_run(r, size_pt=9.8, italic=True, color=MUTED_RGB)
    return p


def add_figure(doc, image_path, width_cm, caption):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(image_path), width=Cm(width_cm))
    add_caption(doc, caption)


def add_styled_table(doc, headers, rows, col_widths_cm, alignments, font_size_pt=9.0, bold_last_row=False):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    mark_row_header(table.rows[0])
    for c_idx, header in enumerate(headers):
        cell = table.rows[0].cells[c_idx]
        cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, HEADER_BG_HEX)
        set_cell_margins(cell, top=70, bottom=70, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = alignments[c_idx]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(header)
        style_run(r, size_pt=font_size_pt, bold=True, color=NAVY_RGB)

    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx + 1]
        mark_row_cant_split(row)
        is_last_bold = bold_last_row and (r_idx == len(rows) - 1)
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_last_bold:
                set_cell_shading(cell, SUBTLE_BG_HEX)
            set_cell_margins(cell, top=55, bottom=55, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = alignments[c_idx]
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            add_rich_runs(p, str(val), size_pt=font_size_pt, bold=is_last_bold, color=NAVY_RGB)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)
    return table


def generate_docx(data, out_path):
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    add_page_number_footer(section)

    fx2, sp2, h2h2 = data["fx_w2"], data["sp_w2"], data["h2h_w2"]
    fx4_sum, sp4_sum, h2h4 = data["fx_sum"], data["sp_sum"], data["h2h_w4"]

    # ---------------- COVER PAGE ----------------
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(20)
    p.paragraph_format.space_after = Pt(3)
    style_run(p.add_run("ĐẠI HỌC BÁCH KHOA HÀ NỘI"), size_pt=13, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    style_run(p.add_run("TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG"), size_pt=13, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(105)
    p.paragraph_format.space_after = Pt(8)
    style_run(p.add_run("BÁO CÁO TỔNG KẾT PROJECT 1"), size_pt=24, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(32)
    style_run(p.add_run("BÁO CÁO HOÀN CHỈNH (TUẦN 1 – TUẦN 4)"), size_pt=13.5, bold=True, color=MUTED_RGB)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    style_run(p.add_run("ỨNG DỤNG REINFORCEMENT LEARNING"), size_pt=17, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    style_run(p.add_run("TRONG XÂY DỰNG AGENT CHƠI POKER"), size_pt=17, bold=True)

    for idx, (label, val) in enumerate([
        ("Giảng viên hướng dẫn", "Ths. Vũ Đức Vượng"),
        ("Sinh viên thực hiện", "Tạ Đình Quốc"),
        ("Thời gian thực hiện", "4 tuần (Tháng 12/2026)"),
    ]):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(3.4)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(8.0))
        p.paragraph_format.space_before = Pt(48 if idx == 0 else 0)
        p.paragraph_format.space_after = Pt(7)
        style_run(p.add_run(f"{label}\t{val}"), size_pt=13, bold=False)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(95)
    p.paragraph_format.space_after = Pt(0)
    style_run(p.add_run("Hà Nội, tháng 12 năm 2026"), size_pt=12, italic=True, color=MUTED_RGB)

    # ---------------- CHAPTER 1 ----------------
    add_chapter(doc, "Chương 1. Giới thiệu đề tài", page_break=True)

    add_subhead(doc, "1.1. Lý do chọn đề tài")
    add_body(
        doc,
        "Reinforcement Learning (RL) — nhánh học máy trong đó agent tự học cách ra quyết định tuần tự thông qua tương "
        "tác trực tiếp với môi trường và tín hiệu thưởng/phạt — là hướng tiếp cận chủ đạo cho nhiều bài toán điều "
        "khiển và trò chơi chiến lược [5]. Khác với supervised learning đòi hỏi bộ dữ liệu gán nhãn sẵn, RL cho phép "
        "agent tự khám phá và cải thiện chiến lược nhằm tối đa hóa lợi ích kỳ vọng dài hạn."
    )
    add_body(
        doc,
        "Poker là bài toán chuẩn mực thuộc lớp Imperfect-Information Game — dạng trò chơi mà mỗi người chơi không quan "
        "sát được toàn bộ trạng thái của ván đấu, cụ thể là bài riêng của đối thủ. Người chơi phải đưa ra quyết định "
        "dưới sự bất định, dựa trên cả sức mạnh bài hiện tại lẫn chuỗi hành động cược đã diễn ra. Việc xây dựng agent "
        "chơi Heads-up Limit Texas Hold’em bằng Deep Q-Network (DQN) và đối chiếu hai cơ chế huấn luyện — đấu với "
        "fixed opponents và self-play — giúp nắm vững trọn vẹn quy trình từ mô hình hóa, cài đặt thuật toán đến đánh "
        "giá khả năng tổng quát hóa."
    )

    add_subhead(doc, "1.2. Mục tiêu, phạm vi và câu hỏi nghiên cứu")
    add_bullet(doc, "Phạm vi trò chơi", "Biến thể Heads-up Limit Texas Hold’em hai người chơi, mức tăng cược cố định, chỉ dùng chip ảo (1 BB = 2 chip), không liên quan đến giao dịch tiền thật.")
    add_bullet(doc, "Mục tiêu thuật toán", "Cài đặt DQN bằng PyTorch áp dụng legal-action masking (kỹ thuật lọc bỏ hành động sai luật) và chỉ dùng thông tin người chơi được phép quan sát; huấn luyện và so sánh hai mô hình cùng ngân sách 100.000 ván theo hai chế độ: fixed-opponent training và self-play với frozen snapshot pool.")
    add_bullet(doc, "Câu hỏi nghiên cứu", "Huấn luyện bằng self-play có giúp agent chơi tốt hơn trước các held-out opponents — nhóm đối thủ có chiến lược chưa từng xuất hiện lúc huấn luyện — so với huấn luyện cùng fixed opponents hay không?")
    add_bullet(doc, "Sản phẩm bàn giao", "Môi trường Heads-up chuẩn hóa đã kiểm thử, mã nguồn huấn luyện/đánh giá tái lập được, bộ 5 held-out opponents, web simulator cho phép người dùng chơi trực tiếp với AI, bộ 25 unit test tự động và báo cáo tổng kết thực nghiệm.")

    add_subhead(doc, "1.3. Tổng kết tiến độ thực hiện 4 tuần")
    add_body(
        doc,
        "Toàn bộ hạng mục trong kế hoạch 4 tuần đều đã hoàn thành, xác minh bằng kiểm thử tự động và dữ liệu thực "
        "nghiệm tái lập được như trình bày tại Bảng 1.1."
    )
    add_styled_table(
        doc,
        ["Giai đoạn", "Kế hoạch theo đề xuất", "Kết quả đã hoàn thành và xác minh"],
        data["plan_rows"],
        [2.0, 6.2, 8.4],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=9.0,
    )
    add_caption(doc, "Bảng 1.1. Đối chiếu kế hoạch 4 tuần trong đề xuất với kết quả hoàn thành thực tế.")

    # ---------------- CHAPTER 2 ----------------
    add_chapter(doc, "Chương 2. Cơ sở lý thuyết và mô hình hóa bài toán", page_break=True)

    add_subhead(doc, "2.1. Luật chơi Heads-up Limit Texas Hold’em")
    add_body(
        doc,
        "Heads-up Limit Texas Hold’em diễn ra giữa hai người chơi qua bốn vòng cược: preflop (0 lá bài chung), flop "
        "(3 lá), turn (4 lá) và river (5 lá). Đầu mỗi ván, mỗi người nhận 2 hole cards — hai lá bài riêng úp chỉ chủ "
        "nhân nhìn thấy. Người giữ vị trí button đặt small blind (mức cược bắt buộc nhỏ = 1 chip) và hành động trước "
        "ở preflop; người còn lại đặt big blind (mức cược bắt buộc lớn = 2 chip) và hành động trước ở cả ba vòng sau "
        "(flop, turn, river) theo chuẩn luật heads-up [7]. Hai vị trí luân phiên nhau qua từng ván để bảo đảm công bằng."
    )
    add_body(
        doc,
        "Mức tăng cược cố định là 2 chip (= 1 BB) ở preflop và flop, tăng gấp đôi thành 4 chip (= 2 BB) ở turn và "
        "river; mỗi vòng cho phép tối đa 4 lần raise [6]. Tại mỗi lượt, người chơi chọn một hành động hợp lệ trong "
        "{call, raise, fold, check}. Ván dừng ngay nếu có người fold; nếu cả hai đi hết river, hai bên bước vào "
        "showdown — lật bài để so tổ hợp 5 lá mạnh nhất ghép từ 2 hole cards và 5 community cards (bài chung trên bàn)."
    )

    add_subhead(doc, "2.2. Nền tảng Reinforcement Learning, MDP và Imperfect-Information Game")
    add_body(
        doc,
        "Trong khuôn khổ Reinforcement Learning [5], bài toán ra quyết định tuần tự thường được mô hình hóa bằng "
        "Markov Decision Process (MDP) — mô hình toán học gồm bộ năm thành phần (S, A, P, R, γ). Tại mỗi bước t, "
        "agent quan sát trạng thái s<sub>t</sub> thuộc tập S, chọn hành động a<sub>t</sub> thuộc tập A theo một policy "
        "π(a | s) (quy tắc xác định hành động cần chọn tại mỗi trạng thái), rồi môi trường chuyển sang trạng thái kế "
        "tiếp s<sub>t+1</sub> theo xác suất P(s<sub>t+1</sub> | s<sub>t</sub>, a<sub>t</sub>) và trả về reward "
        "r<sub>t</sub>. Mục tiêu của agent là tìm policy tối ưu nhằm cực đại hóa giá trị kỳ vọng của return "
        "G<sub>t</sub> — tổng reward chiết khấu tích lũy từ bước t đến cuối ván:"
    )
    add_equation_image(doc, "eq_return")
    add_body(
        doc,
        "Trong đó γ thuộc [0, 1) là discount factor — tham số quyết định mức độ ưu tiên phần thưởng tương lai so với "
        "phần thưởng tức thời. Riêng với Poker, trò chơi thuộc lớp zero-sum Imperfect-Information Game (tổng thắng thua "
        "của hai người bằng 0 và bài đối thủ bị che khuất). Khi nhìn từ góc độ một agent đang đối đầu với đối thủ cố "
        "định theo từng chặng, bài toán trở thành POMDP — dạng mở rộng của MDP trong đó agent không nhận trực tiếp "
        "trạng thái đầy đủ mà chỉ nhận observation s<sub>t</sub> chứa thông tin hợp lệ của riêng mình. Bảng 2.1 trình "
        "bày ánh xạ cụ thể của bài toán trên môi trường RLCard 1.2.0 [1, 6]."
    )
    add_styled_table(
        doc,
        ["Thành phần", "Mô tả kỹ thuật trong hệ thống"],
        data["mdp_rows"],
        [3.4, 13.2],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=9.1,
    )
    add_caption(doc, "Bảng 2.1. Mô hình hóa bài toán Heads-up Limit Texas Hold’em trên RLCard 1.2.0.")

    add_subhead(doc, "2.3. Value-based RL và thuật toán Q-Learning")
    add_body(
        doc,
        "Nhóm thuật toán Value-based RL giải bài toán tối ưu thông qua việc ước lượng action-value function "
        "Q<sup>π</sup>(s, a) — kỳ vọng return khi đứng ở trạng thái s, thực hiện hành động a rồi sau đó tuân theo "
        "policy π:"
    )
    add_equation_image(doc, "eq_q_pi")
    add_body(
        doc,
        "Hàm giá trị tối ưu Q*(s, a) thỏa mãn Bellman Optimality Equation — phương trình đệ quy liên hệ giá trị hiện "
        "tại với giá trị tốt nhất của trạng thái kế tiếp:"
    )
    add_equation_image(doc, "eq_bellman")
    add_body(
        doc,
        "Q-Learning là thuật toán nền tảng thuộc nhóm off-policy Temporal-Difference (TD) learning — cho phép học trực "
        "tiếp Q* từ dữ liệu tương tác mà không cần biết trước mô hình xác suất chuyển trạng thái P, ngay cả khi dữ liệu "
        "được thu thập bởi một policy thăm dò khác. Ở dạng tabular Q-Learning (lưu bảng Q rời rạc), sau mỗi bước "
        "(s<sub>t</sub>, a<sub>t</sub>, r<sub>t</sub>, s<sub>t+1</sub>), giá trị Q được cập nhật bằng quy tắc:"
    )
    add_equation_image(doc, "eq_qlearning")
    add_body(
        doc,
        "Trong đó α là learning rate — bước nhảy điều chỉnh tốc độ cập nhật, còn đại lượng nằm trong ngoặc vuông là "
        "TD error δ<sub>t</sub> — sai lệch giữa ước lượng đích mới quan sát và ước lượng hiện tại. Để tránh kẹt ở "
        "chiến lược tối ưu cục bộ, Q-Learning dùng ε-greedy policy nhằm cân bằng giữa exploration (chọn ngẫu nhiên "
        "hành động hợp lệ với xác suất ε để thăm dò trạng thái chưa biết) và exploitation (chọn hành động có Q lớn nhất "
        "với xác suất 1 − ε). Trong Poker, tổ hợp 2 lá bài riêng, 5 lá bài chung và lịch sử cược tạo ra không gian "
        "trạng thái quá lớn khiến tabular Q-Learning không thể lưu trữ hay hội tụ, vì vậy cần dùng mạng nơ-ron sâu để "
        "xấp xỉ hàm Q."
    )

    add_subhead(doc, "2.4. Deep Q-Network (DQN) và Double DQN có legal-action masking")
    add_body(
        doc,
        "Deep Q-Network (DQN) [2] mở rộng Q-Learning bằng cách dùng mạng nơ-ron sâu Q(s, a; θ) có bộ tham số θ để ánh "
        "xạ trực tiếp vectơ observation 72 chiều sang 4 giá trị hành động. Tuy nhiên, việc kết hợp bootstrap của TD "
        "learning với mạng nơ-ron phi tuyến dễ gây mất ổn định hoặc phân kỳ. Để khắc phục, DQN trong đề tài tích hợp "
        "bốn kỹ thuật cốt lõi:"
    )
    add_bullet(
        doc,
        "Experience Replay",
        "Mọi mẫu chuyển trạng thái (s<sub>t</sub>, a<sub>t</sub>, r<sub>t</sub>, s<sub>t+1</sub>, mask<sub>t+1</sub>, d<sub>t</sub>) được lưu vào một replay buffer dạng hàng đợi vòng. Khi huấn luyện, thuật toán rút ngẫu nhiên các mini-batch độc lập nhằm phá vỡ tương quan thời gian giữa các nước đi liên tiếp và tái sử dụng nhiều lần mỗi ván đấu."
    )
    add_bullet(
        doc,
        "Target Network",
        "Hệ thống duy trì thêm một bản sao chậm cập nhật Q(s, a; θ<sup>−</sup>) giữ cố định trọng số trong nhiều bước để tính TD target, chỉ đồng bộ θ<sup>−</sup> ← θ định kỳ sau mỗi C bước cập nhật. Cơ chế này tránh hiện tượng giá trị đích dịch chuyển liên tục theo từng bước gradient."
    )
    add_bullet(
        doc,
        "Legal-action masking",
        "Trong Poker, tập legal_actions A(s) thay đổi tùy tình huống (ví dụ không thể check khi đang đối mặt lệnh raise, hoặc không thể raise khi đã đạt trần 4 lần cược/vòng). Trước khi lấy argmax hay max, các hành động không thuộc A(s) bị gán giá trị −∞. Riêng tại terminal state (d<sub>t</sub> = 1, kết thúc ván), thành phần bootstrap được đặt bằng 0 tuyệt đối."
    )
    add_bullet(
        doc,
        "Smooth L1 Loss và Gradient Clipping",
        "Thay vì Mean Squared Error nhạy cảm với ngoại lai, hàm mất mát Smooth L1 (Huber loss) kết hợp cắt chuẩn gradient ở ngưỡng 10,0 giúp giảm dao động trọng số trước phương sai phần thưởng lớn của Poker."
    )
    add_body(
        doc,
        "Với Standard DQN [2], hành động tham lam và TD target có legal-action masking được tính theo hai biểu thức:"
    )
    add_equation_image(doc, "eq_greedy_mask")
    add_equation_image(doc, "eq_td_dqn")
    add_body(
        doc,
        "Một hạn chế kinh điển của Standard DQN là overestimation bias — hiện tượng phép toán max dùng cùng một mạng "
        "để vừa chọn hành động vừa đánh giá giá trị làm nảy sinh sai lệch dương khi ước lượng Q còn nhiễu. Double DQN "
        "[3] khắc phục bằng cách tách hai vai trò: dùng online network θ để chọn hành động tốt nhất trong tập hợp lệ "
        "A(s<sub>t+1</sub>), sau đó dùng target network θ<sup>−</sup> để ước lượng giá trị của đúng hành động đó:"
    )
    add_equation_image(doc, "eq_td_ddqn")
    add_body(
        doc,
        "Cả hai biến thể đều tối thiểu hóa hàm mất mát Smooth L1 trên mini-batch rút từ replay buffer D:"
    )
    add_equation_image(doc, "eq_loss")
    add_body(
        doc,
        "Bảng 2.2 tóm tắt trình tự 6 bước của vòng lặp huấn luyện DQN / Double DQN triển khai trong hệ thống."
    )
    add_styled_table(
        doc,
        ["Giai đoạn", "Thao tác trong vòng lặp huấn luyện DQN / Double DQN"],
        data["dqn_steps_rows"],
        [2.2, 14.4],
        [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=8.9,
    )
    add_caption(doc, "Bảng 2.2. Luồng thuật toán huấn luyện DQN và Double DQN áp dụng legal-action masking.")

    add_subhead(doc, "2.5. Self-Play với Frozen Snapshot Pool")
    add_body(
        doc,
        "Huấn luyện với fixed opponents (tập đối thủ cố định lập trình sẵn) giúp môi trường ổn định, nhưng agent dễ "
        "học thành exploitative policy — chiến lược chuyên khai thác sơ hở đặc thù của riêng nhóm đối thủ đó và kém "
        "linh hoạt khi gặp lối chơi mới. Ngược lại, self-play — phương pháp để agent tự thi đấu với các phiên bản của "
        "chính mình — tạo ra lộ trình học tự động mà không cần thiết kế trước đối thủ mạnh [4]."
    )
    add_body(
        doc,
        "Tuy nhiên, naive self-play (chỉ đấu với bản sao mới nhất đang thay đổi liên tục) thường gặp hai vấn đề lớn: "
        "non-stationarity — phân bố hành vi đối thủ biến động liên tục làm mất tính ổn định của MDP — và catastrophic "
        "forgetting — mạng quên cách đối phó với các chiến lược cũ khi chạy theo lối chơi mới. Để xử lý, đề tài áp "
        "dụng cơ chế frozen snapshot pool — kho lưu định kỳ các bản sao trọng số đóng băng của chính agent (tối đa 20 "
        "snapshot). Ở mỗi chặng 250 ván, một đối thủ được chọn theo chế độ mixed (50 % bản mới nhất + 50 % ngẫu nhiên "
        "các bản cũ), giữ cố định trọn chặng kèm nhiễu thăm dò nhỏ ε<sub>opp</sub> = 0,05 nhằm duy trì độ đa dạng "
        "trạng thái."
    )

    # ---------------- CHAPTER 3 ----------------
    add_chapter(doc, "Chương 3. Thiết kế hệ thống và triển khai", page_break=True)

    add_subhead(doc, "3.1. Kiến trúc mã nguồn toàn dự án")
    add_body(
        doc,
        "Hệ thống được phát triển theo cấu trúc mô-đun trên Python 3.12, RLCard 1.2.0 và PyTorch 2.15.0 (CPU), tách "
        "biệt rõ giữa môi trường, agent, vòng huấn luyện, bộ đánh giá, web simulator và unit test (Bảng 3.1)."
    )
    add_styled_table(
        doc,
        ["Tệp / Mô-đun", "Vai trò và chức năng chính"],
        data["arch_rows"],
        [4.8, 11.8],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=8.8,
    )
    add_caption(doc, "Bảng 3.1. Cấu trúc mã nguồn hoàn chỉnh của dự án.")

    add_subhead(doc, "3.2. Môi trường HeadsUpLimitHoldem")
    add_body(
        doc,
        "Khi kiểm tra lớp LimitholdemEnv mặc định của RLCard 1.2.0 ở tuần 1, ba vấn đề ảnh hưởng trực tiếp đến luật "
        "heads-up và tính chính xác của dữ liệu đã được phát hiện và khắc phục trong lớp HeadsUpLimitHoldem "
        "(poker_env.py):"
    )
    add_bullet(doc, "Reset lịch sử raise đầu ván", "RLCard mặc định tạo observation đầu ván trước khi xóa history_raise_nums, làm rò rỉ số lần raise của ván cũ sang đầu ván mới. HeadsUpLimitHoldem đặt lại mảng này về [0, 0, 0, 0] trước khi gọi super().reset().")
    add_bullet(doc, "Đúng thứ tự lượt heads-up", "Small blind hành động trước ở preflop; ngay khi chuyển sang flop, turn và river, môi trường tự động trao lượt đầu cho big blind (1 − small_blind) nếu ván chưa kết thúc.")
    add_bullet(doc, "Chặn hành động bất hợp lệ", "Bất kỳ hành động nào nằm ngoài legal_actions đều phát sinh ValueError ngay lập tức thay vì bị môi trường âm thầm thay thế, bảo đảm an toàn cho cả RL agent lẫn người chơi trên UI.")

    add_subhead(doc, "3.3. Nhóm baseline agents và bộ 5 held-out opponents")
    add_body(
        doc,
        "Ba baseline agents của tuần 1 (baselines.py) gồm: random (chọn đều ngẫu nhiên trong legal_actions), check_call "
        "(ưu tiên check → call → fold) và raise_first (ưu tiên raise → check → call → fold). Đây là tập đối thủ dùng "
        "để huấn luyện dqn_fixed và làm mốc đối chứng ban đầu."
    )
    add_body(
        doc,
        "Ở tuần 4, nhằm đo lường khách quan khả năng tổng quát hóa, dự án bổ sung 5 held-out opponents — nhóm đối thủ "
        "hoàn toàn không xuất hiện trong quá trình huấn luyện (heldout_opponents.py) — bao phủ bốn phong cách Poker "
        "kinh điển (Tight/Loose × Passive/Aggressive) cùng một agent dùng mixed strategy. Cả 5 đối thủ đều tuân thủ "
        "hai nguyên tắc bắt buộc: (i) chỉ đọc thông tin hợp lệ trong raw_obs (2 hole cards, community cards hiện tại, "
        "số lần raise ở vòng hiện tại) và legal_actions; (ii) không bao giờ chọn fold khi check miễn phí. Sức mạnh bài "
        "preflop được tính theo công thức Chen chuẩn hóa về [0, 1], còn sức mạnh postflop kết hợp hạng bài thực (từ "
        "High Card đến Straight Flush, phân biệt top pair, overpair và cặp có sẵn trên bàn) với điểm cộng cho flush "
        "draw (thiếu 1 lá để tạo thùng) và open-ended straight draw (thiếu 1 lá ở một trong hai đầu để tạo sảnh) ở flop "
        "và turn (Bảng 3.2)."
    )
    add_styled_table(
        doc,
        ["Held-out opponent", "Đặc trưng chiến lược (không xuất hiện lúc huấn luyện)"],
        data["heldout_desc_rows"],
        [3.4, 13.2],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=9.0,
    )
    add_caption(doc, "Bảng 3.2. Bộ 5 held-out opponents được thiết kế trong tuần 4 để kiểm thử tổng quát hóa.")

    add_subhead(doc, "3.4. Triển khai DQNAgent và hai chế độ huấn luyện")
    add_body(
        doc,
        "Lớp DQNAgent (dqn_agent.py) sử dụng mạng MLP hai tầng ẩn (72 → 256 → 256 → 4, ReLU) cùng ReplayBuffer vòng "
        "có seed riêng. Trong train.py, mỗi ván chỉ thu thập mẫu chuyển trạng thái từ ghế của agent đang học (luân "
        "phiên ghế 0 và 1 sau mỗi ván) để bảo đảm dqn_fixed và dqn_selfplay sử dụng đúng cùng ngân sách 100.000 ván "
        "(seed 1001). Cấu hình chi tiết của hai mô hình chính thức được liệt kê ở Bảng 3.3."
    )
    add_styled_table(
        doc,
        ["Thành phần", "Cấu hình áp dụng"],
        data["hyper_rows"],
        [4.8, 11.8],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=9.0,
    )
    add_caption(doc, "Bảng 3.3. Cấu hình mạng và hyperparameter cho dqn_fixed và dqn_selfplay.")

    add_subhead(doc, "3.5. Giao diện web simulator tương tác")
    add_body(
        doc,
        "Mô-đun play_ui.py xây dựng web simulator hoàn chỉnh chạy nội bộ bằng ThreadingHTTPServer trong thư viện chuẩn "
        "Python mà không yêu cầu thêm framework web ngoài. Người dùng khởi chạy bằng lệnh python play_ui.py để thi đấu "
        "trực tiếp với dqn_selfplay, dqn_fixed hoặc bất kỳ baseline/held-out opponent nào."
    )
    add_body(
        doc,
        "Phía backend, lớp PokerSession gọi trực tiếp HeadsUpLimitHoldem nên toàn bộ luật chia bài, luân phiên SB/BB, "
        "giới hạn 4 raise/vòng và tính chip khớp 100 % với thí nghiệm. API bảo vệ nghiêm ngặt thông tin ẩn: hole cards "
        "của AI luôn úp (opponent_hand = null) trong suốt ván đấu và chỉ lật khi đi tới showdown (tiếp tục giấu nếu có "
        "bên fold). Các nút Fold, Check, Call, Raise (kèm phím tắt F/X/C/R/N) tự động bật/tắt đúng theo legal_actions. "
        "Bảng Q-values của mô hình DQN chỉ hiển thị sau khi ván kết thúc giúp người dùng phân tích quyết định của AI "
        "mà không gây rò rỉ thông tin giữa ván (Hình 1)."
    )
    add_figure(
        doc,
        Path("figures/giao_dien_poker.png"),
        15.8,
        "Hình 1. Giao diện web simulator (play_ui.py) cho phép người dùng chơi trực tiếp với dqn_selfplay."
    )

    add_subhead(doc, "3.6. Hệ thống unit test tự động")
    add_body(
        doc,
        "Tính đúng đắn của luật chơi, thuật toán DQN, bộ held-out opponents và giao diện HTTP API được xác minh tự "
        "động qua 25 unit test (Bảng 3.4). Toàn bộ 25/25 ca kiểm thử chạy trên CPU trong ~2,8 giây và đều đạt."
    )
    add_styled_table(
        doc,
        ["Tệp kiểm thử", "Số ca", "Nội dung xác minh chính"],
        data["test_rows"],
        [3.3, 1.4, 11.9],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=8.9,
        bold_last_row=True,
    )
    add_caption(doc, "Bảng 3.4. Tổng hợp hệ thống 25 automated unit test trên toàn dự án.")

    # ---------------- CHAPTER 4 ----------------
    add_chapter(doc, "Chương 4. Thiết lập thực nghiệm và kết quả", page_break=True)

    add_subhead(doc, "4.1. Giao thức đánh giá và phân tách tập seed")
    add_body(
        doc,
        "Do Poker chịu phương sai rất lớn từ yếu tố chia bài ngẫu nhiên, toàn bộ thí nghiệm đánh giá (evaluate.py, "
        "evaluate_models.py, evaluate_heldout.py) áp dụng kỹ thuật paired deals — chạy hai ván liên tiếp trên cùng một "
        "bộ bài đã chia nhưng hoán đổi vị trí ghế 0 và ghế 1 giữa hai tác tử. Mỗi seed chạy 1.000 lượt paired deals "
        "(= 2.000 ván/seed); lặp trên 3 seed độc lập cho mỗi cặp đấu (= 6.000 ván/cặp)."
    )
    add_body(
        doc,
        "Chỉ số chính là BB/100 (số big blind thắng ròng trung bình trên 100 ván = 100 × tổng BB ròng / tổng số ván, "
        "với quy đổi cố định 1 BB = 2 chip ảo), báo cáo kèm sample SD (độ lệch chuẩn mẫu qua 3 seed) và win rate (tỷ "
        "lệ ván có phần thưởng dương trên tổng số ván). Bảng 4.1 cho thấy các tập seed được phân tách hoàn toàn giữa "
        "huấn luyện, tuning, validation và kiểm thử để tránh rò rỉ dữ liệu."
    )
    add_styled_table(
        doc,
        ["Giai đoạn", "Seed sử dụng", "Quy mô", "Mục đích"],
        data["seed_rows"],
        [3.6, 2.7, 3.3, 7.0],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=8.8,
    )
    add_caption(doc, "Bảng 4.1. Phân tách tập seed qua các giai đoạn thực nghiệm.")

    add_subhead(doc, "4.2. Kết quả đối chứng baseline (Tuần 1)")
    add_body(
        doc,
        "Bảng 4.2 tổng hợp kết quả 3 cặp đấu baseline ở tuần 1 trên tập seed [11, 29, 47] (18.000 ván, "
        "ket_qua_tuan_1.json). Phép chạy kiểm chứng lại sau tuần 4 cho kết quả trùng khớp chính xác 100 %."
    )
    add_styled_table(
        doc,
        ["Agent", "Đối thủ", "Số ván", "BB/100", "Sample SD", "Win rate"],
        data["w1_rows"],
        [2.6, 2.6, 2.0, 2.6, 3.0, 3.8],
        [
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=9.2,
    )
    add_caption(doc, "Bảng 4.2. Kết quả đánh giá 3 baseline agents trên tập seed [11, 29, 47] (18.000 ván).")
    add_body(
        doc,
        "Agent random thua sâu trước cả check_call (−114,90 BB/100) và raise_first (−286,50 BB/100) vì thường xuyên "
        "chọn fold ngẫu nhiên. Giữa check_call và raise_first, cả hai đều không bao giờ fold nên luôn đi đến showdown "
        "với số chip đóng góp như nhau; dưới cơ chế paired deals hoán đổi ghế, phần thưởng hai lượt triệt tiêu chính "
        "xác thành 0,00 ± 0,00 BB/100."
    )

    add_subhead(doc, "4.3. Hyperparameter tuning cho Self-Play và quá trình huấn luyện (Tuần 2 – 3)")
    add_body(
        doc,
        "Với dqn_fixed, thử nghiệm ban đầu cho thấy learning rate 5e-4 khiến giá trị Q dao động mạnh; khi hạ xuống "
        "1e-4 và tăng target_update_every lên 2.000 bước cập nhật với Double DQN, mô hình hội tụ ổn định và đạt trung "
        f"bình validation {fmt_num(data['fixed_log']['history'][-1]['val']['avg_bb_per_100'], 2, signed=True)} BB/100 "
        "tại mốc 100.000 ván."
    )
    add_body(
        doc,
        "Với dqn_selfplay, 7 cấu hình ứng viên được chạy khảo sát trong tune_selfplay.py (50.000 ván/cấu hình, seed "
        "2001, tổng 350.000 ván) và đánh giá trên validation seeds [101, 203] (Bảng 4.3). Bốn yếu tố khảo sát gồm "
        "pool_mode (mixed / latest / uniform), snapshot_interval (2.000 / 5.000 / 10.000 ván), learning rate (1e-4 / "
        "2e-4) và loại TD target (Double DQN / Standard DQN)."
    )
    add_styled_table(
        doc,
        ["Cấu hình", "Pool", "Chu kỳ", "lr", "TD target", "TB BB/100", "Min BB/100", "vs raise_first"],
        data["tuning_rows"],
        [4.1, 1.5, 1.5, 1.2, 2.0, 2.1, 2.1, 2.1],
        [
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=8.4,
    )
    add_caption(doc, "Bảng 4.3. Kết quả hyperparameter tuning 7 cấu hình self-play (50.000 ván/cấu hình, validation seeds [101, 203]).")
    add_body(
        doc,
        "Kết quả tuning cho thấy ba xu hướng rõ nét: (i) pool_mode = mixed vượt trội latest và uniform trong việc giảm "
        "thua ở trường hợp xấu nhất; (ii) snapshot_interval = 5.000 ván cân bằng tốt nhất giữa tốc độ tiến hóa đối thủ "
        "và độ ổn định; (iii) trong bối cảnh self-play, Standard DQN có legal-action masking (sp_mixed_5k_std_lr1e4) "
        "đạt hiệu quả vượt xa Double DQN (+71,80 so với +36,87 BB/100 trung bình, trường hợp xấu nhất −20,45 so với "
        "−27,15 BB/100) vì Double DQN có xu hướng ước lượng quá thận trọng khi đối thủ tự thay đổi. Cấu hình tốt nhất "
        "này được huấn luyện đủ 100.000 ván (seed 1001, 20 snapshot đã lưu) thành models/dqn_selfplay.pt. Hình 2 minh "
        "họa learning curve của hai mô hình chính thức trong suốt 100.000 ván."
    )
    add_figure(
        doc,
        Path("figures/duong_hoc_tuan_2.png"),
        15.8,
        "Hình 2. Learning curve trên tập validation seeds [101, 203] qua 100.000 ván của dqn_fixed và dqn_selfplay."
    )

    add_subhead(doc, "4.4. Đánh giá trên nhóm baseline và đối đầu head-to-head")
    add_body(
        doc,
        "Bảng 4.4 và Hình 3 tổng hợp kết quả đánh giá hai mô hình trên tập baseline test seeds [11, 29, 47] gồm 7 cặp "
        "đấu (6.000 ván/cặp, tổng 42.000 ván, ket_qua_tuan_2.json). Cột cuối ghi tỷ lệ 4 hành động của agent ở cột đầu "
        "(R: raise, C: call, Ch: check, F: fold)."
    )
    add_styled_table(
        doc,
        ["Agent", "Đối thủ", "Số ván", "BB/100", "Sample SD", "Win rate", "Phân bố hành động (%)"],
        data["w2_rows"],
        [2.2, 2.1, 1.3, 1.8, 1.8, 1.8, 5.6],
        [
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=8.3,
    )
    add_caption(doc, "Bảng 4.4. Đánh giá hai mô hình DQN trước 3 baseline agents và head-to-head (seeds [11, 29, 47]).")
    add_figure(
        doc,
        Path("figures/so_sanh_mo_hinh_tuan_2.png"),
        15.8,
        "Hình 3. So sánh BB/100 của dqn_fixed và dqn_selfplay trước nhóm baseline và khi đấu head-to-head."
    )
    add_body(
        doc,
        f"Trước nhóm đối thủ đã gặp trong quá trình huấn luyện, dqn_fixed đạt trung bình {fmt_num(data['fx_w2_avg'], 2, signed=True)} "
        f"BB/100 và dương trên cả ba cặp (+231,08 trước random, +9,88 trước check_call, +2,28 trước raise_first) nhờ "
        f"lối đánh cược dày (tỷ lệ raise 63,3–72,1 %). Ngược lại, dù hoàn toàn chưa gặp nhóm baseline khi huấn luyện, "
        f"dqn_selfplay vẫn thắng lớn random (+166,86 BB/100) và áp đảo raise_first với +56,51 ± 27,00 BB/100 (cao hơn "
        f"dqn_fixed hơn 54 BB/100), nhưng thua nhẹ trước check_call (−12,14 BB/100). Trong 6.000 ván head-to-head, hai "
        f"mô hình gần như ngang sức (+0,36 ± 9,30 BB/100 nghiêng nhẹ về dqn_selfplay)."
    )

    add_subhead(doc, "4.5. Đánh giá khả năng tổng quát hóa trên 5 held-out opponents (Tuần 4)")
    add_body(
        doc,
        "Để kiểm chứng trực tiếp câu hỏi nghiên cứu, dqn_fixed, dqn_selfplay và cả 3 baseline agents được đánh giá "
        "trước toàn bộ 5 held-out opponents trên tập seed giữ riêng [307, 409, 521] (6.000 ván/cặp, tổng 156.000 ván "
        "gồm cả cặp head-to-head, dữ liệu tại ket_qua_tuan_4.json). Bảng 4.5 trình bày kết quả chi tiết kèm chỉ số "
        "chẩn đoán free-fold rate — tỷ lệ agent chọn fold trong những lượt được check miễn phí."
    )
    add_styled_table(
        doc,
        [
            "Held-out opponent",
            "dqn_fixed\nBB/100 ± SD",
            "dqn_fixed\nWin rate",
            "dqn_fixed\nFree-Fold",
            "dqn_selfplay\nBB/100 ± SD",
            "dqn_selfplay\nWin rate",
            "dqn_selfplay\nFree-Fold",
        ],
        data["w4_main_rows"],
        [3.1, 2.7, 1.9, 1.8, 2.7, 2.0, 2.4],
        [
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=8.2,
        bold_last_row=True,
    )
    add_caption(doc, "Bảng 4.5. So sánh dqn_fixed và dqn_selfplay trên 5 held-out opponents (seeds [307, 409, 521], 6.000 ván/cặp).")

    add_body(
        doc,
        "Bảng 4.6 đối chiếu trực tiếp cả 3 baseline tuần 1 với hai mô hình DQN trên cùng 5 held-out opponents và cùng "
        "tập seed [307, 409, 521]."
    )
    add_styled_table(
        doc,
        ["Agent", "TP", "TAG", "Mixed", "LP", "LAG", "TB BB/100", "Min BB/100"],
        data["w4_baseline_rows"],
        [2.4, 1.9, 1.9, 1.9, 1.9, 1.9, 2.3, 2.4],
        [
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=8.6,
    )
    add_caption(doc, "Bảng 4.6. Tổng hợp BB/100 của 3 baseline và 2 mô hình DQN trên 5 held-out opponents (TP: tight_passive, TAG: tight_aggressive, LP: loose_passive, LAG: loose_aggressive).")

    add_figure(
        doc,
        Path("figures/ket_qua_heldout_tuan_4.png"),
        15.8,
        "Hình 4. Hiệu quả BB/100 trên 5 held-out opponents và các chỉ số tổng hợp trên tập seed [307, 409, 521]."
    )

    add_body(
        doc,
        "Bảng 4.7 và Hình 5 phân tích sâu cấu trúc hành động của hai mô hình trước nhóm held-out opponents, chỉ ra "
        "nguyên nhân tạo nên sự khác biệt hiệu năng giữa dqn_fixed và dqn_selfplay."
    )
    add_styled_table(
        doc,
        ["Mô hình", "Raise (%)", "Call (%)", "Check (%)", "Fold (%)", "Free-Fold (%)"],
        data["w4_action_rows"],
        [3.1, 2.5, 2.5, 2.5, 2.5, 3.5],
        [
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=9.0,
    )
    add_caption(doc, "Bảng 4.7. Phân bố hành động trung bình và free-fold rate trước 5 held-out opponents.")

    add_figure(
        doc,
        Path("figures/phan_bo_hanh_dong_tuan_4.png"),
        15.8,
        "Hình 5. Phân bố hành động trung bình và tỷ lệ free-fold theo từng held-out opponent."
    )

    add_subhead(doc, "4.6. Trả lời câu hỏi nghiên cứu")
    add_body(
        doc,
        "Từ số liệu trên cả hai tập seed kiểm thử độc lập ([11, 29, 47] và [307, 409, 521]), câu trả lời cho câu hỏi "
        "nghiên cứu mang tính hai chiều rõ rệt: Trong ngân sách 100.000 ván với kiến trúc MLP-DQN trên observation 72 "
        "chiều, self-play KHÔNG tự động đạt điểm trung bình BB/100 cao hơn trên mọi held-out opponent, nhưng cải "
        "thiện đáng kể khả năng chống chịu trước các đối thủ rộng/hung hăng và giảm rủi ro ở trường hợp xấu nhất:"
    )
    add_bullet(
        doc,
        "Vượt xa baseline yếu",
        "Cả hai mô hình DQN đều vượt trội random (−32,96 BB/100) và check_call (−35,57 BB/100) trên tập held-out, đồng thời đạt lợi nhuận dương trước 3/5 đối thủ chưa gặp (tight_passive, tight_aggressive, mixed_strength)."
    )
    add_bullet(
        doc,
        "Ưu thế trung bình của dqn_fixed trước đối thủ chặt",
        f"dqn_fixed đạt trung bình 5 held-out opponents cao hơn ({fmt_num(fx4_sum['avg_bb_per_100'], 2, signed=True)} so với {fmt_num(sp4_sum['avg_bb_per_100'], 2, signed=True)} BB/100). Lý do là dqn_fixed học phong cách raise rất dày (67,3 %), tạo áp lực lớn giúp khai thác hiệu quả các đối thủ chơi chặt sẵn sàng fold bài yếu (tương tự việc raise_first đạt tới +56,18 và +69,33 BB/100 trước tight_passive và mixed_strength)."
    )
    add_bullet(
        doc,
        "Độ chống chịu tốt hơn của dqn_selfplay trước đối thủ khó",
        "Ngược lại, trước hai đối thủ khó nhất (loose_passive và loose_aggressive — những đối thủ trừng phạt lối đánh raise bừa), dqn_selfplay đều thua ít hơn dqn_fixed (−26,32 so với −28,93 BB/100 trước LP; −71,00 ± 1,81 so với −75,02 ± 8,92 BB/100 trước LAG, với sample SD thấp hơn gần 5 lần). Điều này khớp với kết quả tuần 2 khi dqn_selfplay thắng vượt trội raise_first (+56,51 so với +2,28 BB/100)."
    )
    add_bullet(
        doc,
        "Kết quả head-to-head nhất quán",
        f"Qua tổng cộng 12.000 ván đối đầu trực tiếp trên hai tập seed độc lập, hai mô hình hoàn toàn cân bằng: {fmt_num(h2h2['bb_per_100_mean'], 2, signed=True)} ± {fmt_num(h2h2['bb_per_100_sample_sd'], 2)} BB/100 trên [11, 29, 47] và {fmt_num(h2h4['bb_per_100_mean'], 2, signed=True)} ± {fmt_num(h2h4['bb_per_100_sample_sd'], 2)} BB/100 trên [307, 409, 521]."
    )
    add_bullet(
        doc,
        "Tác động trực tiếp của lỗi free-fold",
        "Chỉ số chẩn đoán free-fold cho thấy khi được check miễn phí, dqn_selfplay vẫn chọn fold tới 6,2 %–10,7 % số lượt (trung bình 8,95 %), gấp hơn hai lần dqn_fixed (3,86 %). Hành động strictly dominated (luôn kém hơn rõ ràng so với một lựa chọn hợp lệ khác) này làm thất thoát ước tính 10–15 BB/100 và là nguyên nhân chính khiến điểm trung bình của dqn_selfplay thấp hơn."
    )

    # ---------------- CHAPTER 5 ----------------
    add_chapter(doc, "Chương 5. Thảo luận, hạn chế và hướng phát triển", page_break=True)

    add_subhead(doc, "5.1. Phân tích các hạn chế hiện tại")
    add_bullet(
        doc,
        "Giới hạn của observation 72 chiều trong RLCard",
        "52 bit đầu của RLCard gộp chung cả 2 hole cards lẫn 3–5 community cards vào cùng một mặt nạ nhị phân, đồng thời thiếu thông tin pot size, vị trí ghế và lịch sử hành động theo từng người. Vì vậy mạng MLP nhỏ khó phân biệt rạch ròi tình huống có đôi trên tay so với đôi có sẵn trên bàn chung, dẫn đến cả hai mô hình DQN còn thua sâu trước loose_aggressive (−71 đến −75 BB/100)."
    )
    add_bullet(
        doc,
        "Lỗi free-fold từ không gian hành động mặc định của RLCard",
        "RLCard vẫn giữ fold trong danh sách legal_actions ngay cả khi check hoàn toàn miễn phí. Dưới nhiễu ước lượng Q trong self-play, mạng đôi khi gán Q(fold) > Q(check) ở các trạng thái ít gặp, tạo nên free-fold rate 8,95 % ở dqn_selfplay."
    )
    add_bullet(
        doc,
        "Hạn chế của greedy policy trong Imperfect-Information Game",
        "DQN đánh giá theo deterministic greedy policy (luôn chọn một hành động duy nhất có Q cao nhất), trong khi Nash equilibrium — trạng thái cân bằng không bên nào có thể tự đổi chiến lược để có lợi thêm — của Poker đòi hỏi mixed strategy nhằm cân bằng giữa value bet (cược lấy giá trị khi bài mạnh) và bluff (cược gây áp lực khi bài yếu)."
    )
    add_bullet(
        doc,
        "Ngân sách 100.000 ván và tài nguyên CPU",
        "Mỗi mô hình huấn luyện trong 100.000 ván trên CPU (~4,6–8,7 phút/mô hình). Dù đủ chứng minh khả năng học và so sánh công bằng hai chế độ, ngân sách này vẫn nhỏ so với không gian trạng thái lớn của Heads-up Limit Texas Hold’em."
    )

    add_subhead(doc, "5.2. Hướng phát triển tiếp theo")
    add_bullet(
        doc,
        "Nâng cấp state representation",
        "Tách riêng kênh mã hóa hole cards (52 bit) và community cards theo từng vòng flop/turn/river, bổ sung pot size, vị trí SB/BB và chuỗi hành động đối thủ để mạng học tốt hơn sức mạnh tương đối của bài."
    )
    add_bullet(
        doc,
        "Dominated-action masking",
        "Loại bỏ fold khỏi tập hành động ứng viên khi check hợp lệ (giữ nguyên luật môi trường) nhằm triệt tiêu hoàn toàn lỗi free-fold mà không làm sai lệch luật RLCard."
    )
    add_bullet(
        doc,
        "Thuật toán học mixed strategy cho Poker",
        "Mở rộng sang Neural Fictitious Self-Play (NFSP) [4] kết hợp DQN với Average Policy Network, hoặc Deep Counterfactual Regret Minimization (Deep CFR) để tiệm cận Nash equilibrium và giảm khả năng bị khai thác trước các đối thủ hung hăng."
    )
    add_bullet(
        doc,
        "Mở rộng quy mô huấn luyện và đánh giá",
        "Tăng quy mô lên 1–5 triệu ván trên GPU/đa tiến trình, bổ sung phép đo exploitability (mức thua tối đa trước đối thủ phản công tối ưu) và hỗ trợ xuất hand-history chuẩn từ web simulator."
    )

    # ---------------- CHAPTER 6 ----------------
    add_chapter(doc, "Chương 6. Kết luận")
    add_body(
        doc,
        "Dự án đã hoàn tất trọn vẹn kế hoạch 4 tuần của Project 1: chuẩn hóa môi trường Heads-up Limit Texas Hold’em "
        "trên RLCard 1.2.0; cài đặt DQNAgent có legal-action masking bằng PyTorch; huấn luyện, tinh chỉnh và đối chiếu "
        "công bằng hai mô hình dqn_fixed và dqn_selfplay cùng ngân sách 100.000 ván; thiết kế 5 held-out opponents và "
        "thực hiện đánh giá bằng paired deals quy mô lớn (tổng 216.000 ván kiểm thử trên các tập seed độc lập); xây "
        "dựng web simulator tương tác cho phép người dùng chơi trực tiếp với AI; và xác minh toàn hệ thống với 25/25 "
        "unit test đều đạt."
    )
    add_body(
        doc,
        "Kết quả thực nghiệm khẳng định RL agent có thể tự học chiến lược vượt xa các baseline yếu chỉ từ reward cuối "
        "ván. Đánh giá trên 5 held-out opponents làm nổi bật sự đánh đổi rõ ràng: dqn_fixed đạt điểm trung bình tốt hơn "
        "nhờ lối đánh raise dày khai thác nhóm đối thủ chặt, còn dqn_selfplay tạo ra chiến lược cân bằng hơn, chống "
        "chịu tốt hơn trước đối thủ rộng/hung hăng (raise_first, loose_aggressive) và giảm mạnh độ biến động ở trường "
        "hợp xấu nhất. Những phân tích chẩn đoán về free-fold và giới hạn observation 72 chiều mở ra hướng nâng cấp "
        "trực tiếp lên các thuật toán học mixed strategy như NFSP hay Deep CFR."
    )

    # ---------------- REFERENCES ----------------
    add_chapter(doc, "Tài liệu tham khảo")
    for text, url in data["refs"]:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3.5)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(text)
        style_run(r, size_pt=10.2, color=NAVY_RGB)
        add_hyperlink(p, "[Liên kết]", url)

    doc.save(out_path)


# ---------------- PDF GENERATION (ReportLab) ----------------

def register_fonts():
    font_dir = Path("/usr/share/fonts/truetype/liberation")
    pdfmetrics.registerFont(TTFont("LibSerif", str(font_dir / "LiberationSerif-Regular.ttf")))
    pdfmetrics.registerFont(TTFont("LibSerif-Bold", str(font_dir / "LiberationSerif-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("LibSerif-Italic", str(font_dir / "LiberationSerif-Italic.ttf")))
    pdfmetrics.registerFont(TTFont("LibSerif-BoldItalic", str(font_dir / "LiberationSerif-BoldItalic.ttf")))
    pdfmetrics.registerFontFamily(
        "LibSerif",
        normal="LibSerif",
        bold="LibSerif-Bold",
        italic="LibSerif-Italic",
        boldItalic="LibSerif-BoldItalic",
    )


def on_later_pages(canvas, doc):
    canvas.saveState()
    width, _ = A4
    y_line = 1.6 * cm
    canvas.setStrokeColor(RL_BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(doc.leftMargin, y_line, width - doc.rightMargin, y_line)
    canvas.setFont("LibSerif", 10)
    canvas.setFillColor(RL_MUTED)
    canvas.drawRightString(width - doc.rightMargin, 1.12 * cm, str(doc.page))
    canvas.restoreState()


def on_first_page(canvas, doc):
    pass


def generate_pdf(data, out_path):
    register_fonts()
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.05 * cm,
        title="Báo cáo tổng kết Project 1 - Ứng dụng Reinforcement Learning trong xây dựng agent chơi Poker",
        author="Tạ Đình Quốc",
    )

    s_uni = ParagraphStyle("uni", fontName="LibSerif-Bold", fontSize=13, leading=17, alignment=TA_CENTER, textColor=RL_NAVY)
    s_title = ParagraphStyle("title", fontName="LibSerif-Bold", fontSize=23, leading=28, alignment=TA_CENTER, textColor=RL_NAVY)
    s_sub = ParagraphStyle("sub", fontName="LibSerif-Bold", fontSize=13, leading=17, alignment=TA_CENTER, textColor=RL_MUTED)
    s_topic = ParagraphStyle("topic", fontName="LibSerif-Bold", fontSize=16.5, leading=22, alignment=TA_CENTER, textColor=RL_NAVY)
    s_meta = ParagraphStyle("meta", fontName="LibSerif", fontSize=12.5, leading=18, alignment=TA_LEFT, textColor=RL_NAVY)
    s_date = ParagraphStyle("date", fontName="LibSerif-Italic", fontSize=12, leading=16, alignment=TA_CENTER, textColor=RL_MUTED)

    s_h1 = ParagraphStyle("h1", fontName="LibSerif-Bold", fontSize=14, leading=18, spaceBefore=10, spaceAfter=6, textColor=RL_NAVY, keepWithNext=True)
    s_h2 = ParagraphStyle("h2", fontName="LibSerif-Bold", fontSize=12, leading=16, spaceBefore=8, spaceAfter=4, textColor=RL_NAVY, keepWithNext=True)
    s_body = ParagraphStyle("body", fontName="LibSerif", fontSize=10.6, leading=14.4, alignment=TA_JUSTIFY, spaceAfter=4.8, textColor=RL_NAVY)
    s_bul = ParagraphStyle("bul", fontName="LibSerif", fontSize=10.4, leading=14.0, alignment=TA_JUSTIFY, leftIndent=18, firstLineIndent=-10, spaceAfter=3.6, textColor=RL_NAVY)
    s_form = ParagraphStyle("form", fontName="LibSerif-Italic", fontSize=10.3, leading=14, alignment=TA_CENTER, spaceBefore=2, spaceAfter=5, textColor=RL_NAVY)
    s_cap = ParagraphStyle("cap", fontName="LibSerif-Italic", fontSize=9.2, leading=12.2, alignment=TA_CENTER, spaceBefore=2, spaceAfter=7, textColor=RL_MUTED)
    s_ref = ParagraphStyle("ref", fontName="LibSerif", fontSize=9.7, leading=13.4, alignment=TA_LEFT, spaceAfter=3.5, textColor=RL_NAVY)

    s_th_c = ParagraphStyle("thc", fontName="LibSerif-Bold", fontSize=8.3, leading=10.5, alignment=TA_CENTER, textColor=RL_NAVY)
    s_th_l = ParagraphStyle("thl", fontName="LibSerif-Bold", fontSize=8.3, leading=10.5, alignment=TA_LEFT, textColor=RL_NAVY)
    s_td_c = ParagraphStyle("tdc", fontName="LibSerif", fontSize=8.2, leading=10.5, alignment=TA_CENTER, textColor=RL_NAVY)
    s_td_l = ParagraphStyle("tdl", fontName="LibSerif", fontSize=8.2, leading=10.5, alignment=TA_LEFT, textColor=RL_NAVY)
    s_td_cb = ParagraphStyle("tdcb", fontName="LibSerif-Bold", fontSize=8.2, leading=10.5, alignment=TA_CENTER, textColor=RL_NAVY)
    s_td_lb = ParagraphStyle("tdlb", fontName="LibSerif-Bold", fontSize=8.2, leading=10.5, alignment=TA_LEFT, textColor=RL_NAVY)

    def make_table(headers, rows, col_widths_cm, aligns, bold_last_row=False):
        t_data = [[Paragraph(h.replace("\n", "<br/>"), s_th_l if a == "L" else s_th_c) for h, a in zip(headers, aligns)]]
        for idx, r in enumerate(rows):
            is_lb = bold_last_row and (idx == len(rows) - 1)
            row_cells = []
            for val, a in zip(r, aligns):
                st = (s_td_lb if a == "L" else s_td_cb) if is_lb else (s_td_l if a == "L" else s_td_c)
                row_cells.append(Paragraph(str(val), st))
            t_data.append(row_cells)
        tbl = Table(t_data, colWidths=[w * cm for w in col_widths_cm], repeatRows=1)
        cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), RL_HEADER_BG),
            ("LINEABOVE", (0, 0), (-1, 0), 0.7, RL_BORDER),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, RL_BORDER),
            ("LINEBELOW", (0, 1), (-1, -1), 0.45, RL_BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
            ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ]
        if bold_last_row:
            cmds.append(("BACKGROUND", (0, -1), (-1, -1), RL_SUBTLE_BG))
        tbl.setStyle(TableStyle(cmds))
        return tbl

    def make_fig(path, width_cm, ratio_h_over_w, cap):
        img = RLImage(str(path), width=width_cm * cm, height=width_cm * ratio_h_over_w * cm)
        return KeepTogether([Spacer(1, 3), img, Paragraph(cap, s_cap)])

    def make_eq(eq_name):
        img_path, w_cm, h_cm = equation_display_size_cm(eq_name, scale=0.76, max_width_cm=14.2)
        return KeepTogether([Spacer(1, 2), RLImage(str(img_path), width=w_cm * cm, height=h_cm * cm), Spacer(1, 3)])

    def bul(lead, text):
        return Paragraph(f'<font color="#215483"><b>•</b></font>  <b>{lead}:</b> {text}', s_bul)

    fx2, sp2, h2h2 = data["fx_w2"], data["sp_w2"], data["h2h_w2"]
    fx4_sum, sp4_sum, h2h4 = data["fx_sum"], data["sp_sum"], data["h2h_w4"]

    story = []
    # Cover Page
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph("ĐẠI HỌC BÁCH KHOA HÀ NỘI", s_uni))
    story.append(Paragraph("TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG", s_uni))
    story.append(Spacer(1, 3.6 * cm))
    story.append(Paragraph("BÁO CÁO TỔNG KẾT PROJECT 1", s_title))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("BÁO CÁO HOÀN CHỈNH (TUẦN 1 – TUẦN 4)", s_sub))
    story.append(Spacer(1, 1.3 * cm))
    story.append(Paragraph("ỨNG DỤNG REINFORCEMENT LEARNING", s_topic))
    story.append(Paragraph("TRONG XÂY DỰNG AGENT CHƠI POKER", s_topic))
    story.append(Spacer(1, 2.0 * cm))
    meta_tbl = Table(
        [
            [Paragraph("Giảng viên hướng dẫn", s_meta), Paragraph("Ths. Vũ Đức Vượng", s_meta)],
            [Paragraph("Sinh viên thực hiện", s_meta), Paragraph("Tạ Đình Quốc", s_meta)],
            [Paragraph("Thời gian thực hiện", s_meta), Paragraph("4 tuần (Tháng 12/2026)", s_meta)],
        ],
        colWidths=[5.0 * cm, 6.2 * cm],
    )
    meta_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(meta_tbl)
    story.append(Spacer(1, 4.0 * cm))
    story.append(Paragraph("Hà Nội, tháng 12 năm 2026", s_date))
    story.append(PageBreak())

    # Chapter 1 (directly after Cover Page — no Abstract)
    story.append(Paragraph("Chương 1. Giới thiệu đề tài", s_h1))
    story.append(Paragraph("1.1. Lý do chọn đề tài", s_h2))
    story.append(Paragraph(
        "Reinforcement Learning (RL) — nhánh học máy trong đó agent tự học cách ra quyết định tuần tự thông qua tương "
        "tác trực tiếp với môi trường và tín hiệu thưởng/phạt — là hướng tiếp cận chủ đạo cho nhiều bài toán điều "
        "khiển và trò chơi chiến lược [5]. Poker thuộc lớp Imperfect-Information Game — dạng trò chơi mà người chơi "
        "không quan sát được bài riêng của đối thủ và phải hành động dựa trên sức mạnh bài hiện tại cùng lịch sử cược. "
        "Việc xây dựng agent chơi Heads-up Limit Texas Hold’em bằng Deep Q-Network (DQN) và đối chiếu hai cơ chế huấn "
        "luyện — fixed-opponent training và self-play — giúp nắm trọn vẹn quy trình từ mô hình hóa đến đánh giá khả "
        "năng tổng quát hóa.",
        s_body,
    ))
    story.append(Paragraph("1.2. Mục tiêu, phạm vi và câu hỏi nghiên cứu", s_h2))
    story.append(bul("Phạm vi trò chơi", "Heads-up Limit Texas Hold’em hai người chơi, mức tăng cược cố định, chỉ dùng chip ảo (1 BB = 2 chip)."))
    story.append(bul("Mục tiêu thuật toán", "Cài đặt DQN bằng PyTorch áp dụng legal-action masking và chỉ dùng thông tin hợp lệ; huấn luyện hai mô hình cùng ngân sách 100.000 ván theo hai chế độ fixed-opponent và self-play với frozen snapshot pool."))
    story.append(bul("Câu hỏi nghiên cứu", "Huấn luyện bằng self-play có giúp agent chơi tốt hơn trước các held-out opponents — nhóm đối thủ có chiến lược chưa từng xuất hiện lúc huấn luyện — so với huấn luyện cùng fixed opponents hay không?"))
    story.append(bul("Sản phẩm bàn giao", "Môi trường Heads-up chuẩn hóa, mã nguồn tái lập được, bộ 5 held-out opponents, web simulator chơi trực tiếp với AI, 25 unit test tự động và báo cáo hoàn chỉnh."))

    story.append(Paragraph("1.3. Tổng kết tiến độ thực hiện 4 tuần", s_h2))
    story.append(make_table(
        ["Giai đoạn", "Kế hoạch theo đề xuất", "Kết quả đã hoàn thành và xác minh"],
        data["plan_rows"],
        [2.0, 6.2, 8.4],
        ["C", "L", "L"],
    ))
    story.append(Paragraph("Bảng 1.1. Đối chiếu kế hoạch 4 tuần trong đề xuất với kết quả hoàn thành thực tế.", s_cap))

    # Chapter 2 — Expanded RL Theory
    story.append(PageBreak())
    story.append(Paragraph("Chương 2. Cơ sở lý thuyết và mô hình hóa bài toán", s_h1))

    story.append(Paragraph("2.1. Luật chơi Heads-up Limit Texas Hold’em", s_h2))
    story.append(Paragraph(
        "Mỗi ván Heads-up Limit Texas Hold’em diễn ra giữa hai người chơi qua bốn vòng cược: preflop (0 lá bài chung), "
        "flop (3 lá), turn (4 lá) và river (5 lá). Mỗi người nhận 2 hole cards (lá bài riêng úp). Vị trí button đặt "
        "small blind (= 1 chip) và đi trước ở preflop; người còn lại đặt big blind (= 2 chip) và đi trước ở flop, turn, "
        "river theo luật heads-up [7]. Mức tăng cược cố định là 2 chip ở hai vòng đầu và 4 chip ở hai vòng sau, tối đa "
        "4 lần raise mỗi vòng [6]. Ván kết thúc ngay nếu có người fold, hoặc đi đến showdown để so tổ hợp 5 lá mạnh nhất.",
        s_body,
    ))

    story.append(Paragraph("2.2. Nền tảng Reinforcement Learning, MDP và Imperfect-Information Game", s_h2))
    story.append(Paragraph(
        "Bài toán ra quyết định tuần tự trong RL [5] được mô hình hóa bằng Markov Decision Process (MDP) gồm bộ năm "
        "(S, A, P, R, γ). Tại bước t, agent nhận trạng thái s<sub>t</sub>, chọn hành động a<sub>t</sub> theo policy "
        "π(a | s) (quy tắc chọn hành động), nhận reward r<sub>t</sub> và chuyển sang s<sub>t+1</sub>. Agent tìm "
        "policy cực đại hóa kỳ vọng của return G<sub>t</sub> — tổng reward chiết khấu theo discount factor γ:",
        s_body,
    ))
    story.append(make_eq("eq_return"))
    story.append(Paragraph(
        "Poker là zero-sum Imperfect-Information Game (tổng lợi ích hai bên bằng 0 và bài đối thủ bị che). Khi giữ cố "
        "định đối thủ trong từng chặng, bài toán trở thành POMDP — agent chỉ nhận observation thay vì trạng thái đầy đủ "
        "(Bảng 2.1).",
        s_body,
    ))
    story.append(make_table(["Thành phần", "Mô tả kỹ thuật trong hệ thống"], data["mdp_rows"], [3.4, 13.2], ["L", "L"]))
    story.append(Paragraph("Bảng 2.1. Mô hình hóa bài toán Heads-up Limit Texas Hold’em trên RLCard 1.2.0.", s_cap))

    story.append(Paragraph("2.3. Value-based RL và thuật toán Q-Learning", s_h2))
    story.append(Paragraph(
        "Value-based RL ước lượng action-value function Q<sup>π</sup>(s, a) — kỳ vọng return khi thực hiện a tại s "
        "rồi đi theo policy π:",
        s_body,
    ))
    story.append(make_eq("eq_q_pi"))
    story.append(Paragraph(
        "Hàm tối ưu Q*(s, a) thỏa Bellman Optimality Equation:",
        s_body,
    ))
    story.append(make_eq("eq_bellman"))
    story.append(Paragraph(
        "Q-Learning là thuật toán off-policy Temporal-Difference (TD) learning học trực tiếp Q* không cần biết mô hình "
        "chuyển trạng thái P, cập nhật bảng Q với learning rate α và TD error δ<sub>t</sub> (sai lệch giữa ước lượng "
        "đích và ước lượng hiện tại), kết hợp ε-greedy policy để cân bằng exploration (thăm dò ngẫu nhiên với xác suất "
        "ε) và exploitation (chọn hành động có Q cao nhất):",
        s_body,
    ))
    story.append(make_eq("eq_qlearning"))
    story.append(Paragraph(
        "Vì tổ hợp lá bài và lịch sử cược trong Poker tạo ra không gian trạng thái quá lớn cho bảng rời rạc, tabular "
        "Q-Learning cần được thay bằng mạng nơ-ron sâu để xấp xỉ hàm Q.",
        s_body,
    ))

    story.append(Paragraph("2.4. Deep Q-Network (DQN) và Double DQN có legal-action masking", s_h2))
    story.append(Paragraph(
        "Deep Q-Network (DQN) [2] dùng mạng nơ-ron Q(s, a; θ) xấp xỉ hàm giá trị hành động từ vectơ observation 72 "
        "chiều, kết hợp bốn kỹ thuật ổn định huấn luyện:",
        s_body,
    ))
    story.append(bul("Experience Replay", "Lưu bộ chuyển trạng thái (s<sub>t</sub>, a<sub>t</sub>, r<sub>t</sub>, s<sub>t+1</sub>, mask<sub>t+1</sub>, d<sub>t</sub>) vào replay buffer vòng và rút mini-batch ngẫu nhiên để phá vỡ tương quan thời gian và tái sử dụng dữ liệu."))
    story.append(bul("Target Network", "Duy trì bản sao chậm cập nhật Q(s, a; θ<sup>−</sup>) giữ cố định trong C bước cập nhật rồi mới đồng bộ θ<sup>−</sup> ← θ để ổn định TD target."))
    story.append(bul("Legal-action masking", "Gán −∞ cho hành động ngoài A(s) khi lấy argmax và khi tính TD target; gán thành phần bootstrap bằng 0 ở terminal state (d<sub>t</sub> = 1)."))
    story.append(bul("Smooth L1 Loss và Gradient Clipping", "Hạn chế tác động từ các mẫu có TD error lớn do phương sai cao của Poker."))
    story.append(Paragraph(
        "Với Standard DQN [2], hành động tham lam và TD target có legal-action masking được tính như sau:",
        s_body,
    ))
    story.append(make_eq("eq_greedy_mask"))
    story.append(make_eq("eq_td_dqn"))
    story.append(Paragraph(
        "Để giảm overestimation bias — sai lệch dương của phép max trong Standard DQN khi ước lượng Q còn nhiễu — "
        "Double DQN [3] tách bước chọn hành động tối ưu (dùng online network θ) khỏi bước đánh giá giá trị (dùng "
        "target network θ<sup>−</sup>):",
        s_body,
    ))
    story.append(make_eq("eq_td_ddqn"))
    story.append(Paragraph(
        "Cả hai biến thể tối thiểu hóa hàm mất mát Smooth L1 trên mini-batch rút từ replay buffer D:",
        s_body,
    ))
    story.append(make_eq("eq_loss"))
    story.append(make_table(
        ["Giai đoạn", "Thao tác trong vòng lặp huấn luyện DQN / Double DQN"],
        data["dqn_steps_rows"],
        [2.2, 14.4],
        ["C", "L"],
    ))
    story.append(Paragraph("Bảng 2.2. Luồng thuật toán huấn luyện DQN và Double DQN áp dụng legal-action masking.", s_cap))

    story.append(Paragraph("2.5. Self-Play với Frozen Snapshot Pool", s_h2))
    story.append(Paragraph(
        "Huấn luyện với fixed opponents dễ sinh exploitative policy — chiến lược chỉ tối ưu cục bộ trước nhóm đối thủ "
        "cố định. Self-play cho phép agent tự đấu với các bản sao của chính mình [4], nhưng naive self-play (chỉ đấu "
        "bản mới nhất) dễ gặp non-stationarity (môi trường thay đổi liên tục) và catastrophic forgetting (quên cách "
        "ứng phó lối chơi cũ). Đề tài dùng frozen snapshot pool — kho lưu định kỳ tối đa 20 bản trọng số đóng băng — "
        "kết hợp lấy mẫu mixed (50 % bản mới nhất + 50 % bản cũ), cố định đối thủ theo chặng 250 ván với ε<sub>opp</sub> = 0,05.",
        s_body,
    ))

    # Chapter 3
    story.append(PageBreak())
    story.append(Paragraph("Chương 3. Thiết kế hệ thống và triển khai", s_h1))
    story.append(Paragraph("3.1. Kiến trúc mã nguồn và môi trường HeadsUpLimitHoldem", s_h2))
    story.append(make_table(["Tệp / Mô-đun", "Vai trò và chức năng chính"], data["arch_rows"], [4.8, 11.8], ["L", "L"]))
    story.append(Paragraph("Bảng 3.1. Cấu trúc mã nguồn hoàn chỉnh của dự án.", s_cap))
    story.append(Paragraph(
        "Lớp HeadsUpLimitHoldem khắc phục ba điểm của RLCard 1.2.0: reset history_raise_nums = [0, 0, 0, 0] trước khi "
        "tạo observation đầu ván, bảo đảm big blind đi trước ở flop/turn/river theo chuẩn heads-up, và báo ValueError "
        "ngay khi phát hiện hành động sai luật.",
        s_body,
    ))

    story.append(Paragraph("3.2. Bộ 5 held-out opponents và cấu hình huấn luyện", s_h2))
    story.append(make_table(["Held-out opponent", "Đặc trưng chiến lược (không xuất hiện lúc huấn luyện)"], data["heldout_desc_rows"], [3.4, 13.2], ["L", "L"]))
    story.append(Paragraph("Bảng 3.2. Bộ 5 held-out opponents được thiết kế trong tuần 4 để kiểm thử tổng quát hóa.", s_cap))
    story.append(make_table(["Thành phần", "Cấu hình áp dụng"], data["hyper_rows"], [4.8, 11.8], ["L", "L"]))
    story.append(Paragraph("Bảng 3.3. Cấu hình mạng và hyperparameter cho dqn_fixed và dqn_selfplay.", s_cap))

    story.append(Paragraph("3.3. Giao diện web simulator và hệ thống unit test", s_h2))
    story.append(Paragraph(
        "Ứng dụng web play_ui.py chạy trên HTTP server chuẩn của Python, gọi trực tiếp HeadsUpLimitHoldem, hỗ trợ "
        "dqn_selfplay, dqn_fixed cùng toàn bộ baseline và held-out opponents. Giao diện ẩn hole cards của AI tới tận "
        "showdown, khóa nút bất hợp lệ và chỉ mở bảng Q-values sau khi ván kết thúc (Hình 1). Toàn bộ 25/25 unit test "
        "đều đạt (Bảng 3.4).",
        s_body,
    ))
    story.append(make_fig(Path("figures/giao_dien_poker.png"), 15.6, 760 / 1240, "Hình 1. Giao diện web simulator (play_ui.py) cho phép người dùng chơi trực tiếp với dqn_selfplay."))
    story.append(make_table(["Tệp kiểm thử", "Số ca", "Nội dung xác minh chính"], data["test_rows"], [3.3, 1.4, 11.9], ["L", "C", "L"], bold_last_row=True))
    story.append(Paragraph("Bảng 3.4. Tổng hợp hệ thống 25 automated unit test trên toàn dự án.", s_cap))

    # Chapter 4
    story.append(PageBreak())
    story.append(Paragraph("Chương 4. Thiết lập thực nghiệm và kết quả", s_h1))
    story.append(Paragraph("4.1. Giao thức đánh giá và phân tách tập seed", s_h2))
    story.append(Paragraph(
        "Tất cả phép đo dùng paired deals (1.000 lượt chia bài × 2 ghế × 3 seed = 6.000 ván/cặp, 1 BB = 2 chip), "
        "phân tách chặt chẽ giữa các tập seed như ở Bảng 4.1.",
        s_body,
    ))
    story.append(make_table(["Giai đoạn", "Seed sử dụng", "Quy mô", "Mục đích"], data["seed_rows"], [3.6, 2.7, 3.3, 7.0], ["L", "C", "C", "L"]))
    story.append(Paragraph("Bảng 4.1. Phân tách tập seed qua các giai đoạn thực nghiệm.", s_cap))

    story.append(Paragraph("4.2. Kết quả baseline (Tuần 1) và hyperparameter tuning (Tuần 2 – 3)", s_h2))
    story.append(make_table(["Agent", "Đối thủ", "Số ván", "BB/100", "Sample SD", "Win rate"], data["w1_rows"], [2.6, 2.6, 2.0, 2.6, 3.0, 3.8], ["L", "L", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.2. Kết quả đánh giá 3 baseline agents trên tập seed [11, 29, 47] (18.000 ván).", s_cap))
    story.append(make_table(["Cấu hình", "Pool", "Chu kỳ", "lr", "TD target", "TB BB/100", "Min BB/100", "vs raise_first"], data["tuning_rows"], [4.1, 1.5, 1.5, 1.2, 2.0, 2.1, 2.1, 2.1], ["L", "C", "C", "C", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.3. Kết quả hyperparameter tuning 7 cấu hình self-play (50.000 ván/cấu hình, validation seeds [101, 203]).", s_cap))
    story.append(make_fig(Path("figures/duong_hoc_tuan_2.png"), 15.6, 3.6 / 9.2, "Hình 2. Learning curve trên tập validation seeds [101, 203] qua 100.000 ván của dqn_fixed và dqn_selfplay."))

    story.append(Paragraph("4.3. Kết quả đánh giá trên baseline (Tuần 2) và 5 held-out opponents (Tuần 4)", s_h2))
    story.append(make_table(["Agent", "Đối thủ", "Số ván", "BB/100", "Sample SD", "Win rate", "Phân bố hành động (%)"], data["w2_rows"], [2.2, 2.1, 1.3, 1.8, 1.8, 1.8, 5.6], ["L", "L", "C", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.4. Đánh giá hai mô hình DQN trước 3 baseline agents và head-to-head (seeds [11, 29, 47]).", s_cap))
    story.append(make_fig(Path("figures/so_sanh_mo_hinh_tuan_2.png"), 15.6, 3.6 / 9.2, "Hình 3. So sánh BB/100 của dqn_fixed và dqn_selfplay trước nhóm baseline và khi đấu head-to-head."))

    story.append(make_table(
        ["Held-out opponent", "dqn_fixed\nBB/100 ± SD", "dqn_fixed\nWin rate", "dqn_fixed\nFree-Fold", "dqn_selfplay\nBB/100 ± SD", "dqn_selfplay\nWin rate", "dqn_selfplay\nFree-Fold"],
        data["w4_main_rows"],
        [3.1, 2.7, 1.9, 1.8, 2.7, 2.0, 2.4],
        ["L", "C", "C", "C", "C", "C", "C"],
        bold_last_row=True,
    ))
    story.append(Paragraph("Bảng 4.5. So sánh dqn_fixed và dqn_selfplay trên 5 held-out opponents (seeds [307, 409, 521]).", s_cap))

    story.append(make_table(["Agent", "TP", "TAG", "Mixed", "LP", "LAG", "TB BB/100", "Min BB/100"], data["w4_baseline_rows"], [2.4, 1.9, 1.9, 1.9, 1.9, 1.9, 2.3, 2.4], ["L", "C", "C", "C", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.6. Tổng hợp BB/100 của 3 baseline và 2 mô hình DQN trên 5 held-out opponents.", s_cap))
    story.append(make_fig(Path("figures/ket_qua_heldout_tuan_4.png"), 15.6, 3.85 / 9.6, "Hình 4. Hiệu quả BB/100 trên 5 held-out opponents và các chỉ số tổng hợp trên tập seed [307, 409, 521]."))

    story.append(make_table(["Mô hình", "Raise (%)", "Call (%)", "Check (%)", "Fold (%)", "Free-Fold (%)"], data["w4_action_rows"], [3.1, 2.5, 2.5, 2.5, 2.5, 3.5], ["L", "C", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.7. Phân bố hành động trung bình và free-fold rate trước 5 held-out opponents.", s_cap))
    story.append(make_fig(Path("figures/phan_bo_hanh_dong_tuan_4.png"), 15.6, 3.6 / 9.6, "Hình 5. Phân bố hành động trung bình và tỷ lệ free-fold theo từng held-out opponent."))

    story.append(Paragraph("4.4. Trả lời câu hỏi nghiên cứu", s_h2))
    story.append(Paragraph(
        f"Trong ngân sách 100.000 ván với MLP-DQN trên observation 72 chiều, self-play không đạt điểm trung bình cao "
        f"hơn trên 5 held-out opponents ({fmt_num(sp4_sum['avg_bb_per_100'], 2, signed=True)} so với "
        f"{fmt_num(fx4_sum['avg_bb_per_100'], 2, signed=True)} BB/100) do dqn_fixed raise dày (67,3 %) khai thác tốt "
        f"đối thủ chặt và do dqn_selfplay thất thoát EV từ free-fold rate 8,95 %. Tuy nhiên, dqn_selfplay chống chịu "
        f"tốt hơn trước các đối thủ rộng/hung hăng (thua ít hơn ở cả loose_passive lẫn loose_aggressive với sample SD "
        f"thấp hơn gần 5 lần, đồng thời thắng vượt trội raise_first +56,51 BB/100 ở tuần 2). Khi đấu head-to-head trên "
        f"cả hai tập seed kiểm thử, hai mô hình ngang sức nhau ({fmt_num(h2h2['bb_per_100_mean'], 2, signed=True)} và "
        f"{fmt_num(h2h4['bb_per_100_mean'], 2, signed=True)} BB/100).",
        s_body,
    ))

    # Chapter 5 & 6
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("Chương 5. Thảo luận, hạn chế và hướng phát triển", s_h1))
    story.append(bul("Observation 72 chiều", "RLCard gộp chung hole cards và community cards vào 52 bit đầu và thiếu thông tin pot size/vị trí, hạn chế khả năng phân biệt sức mạnh bài tinh tế của mạng MLP trong 100.000 ván."))
    story.append(bul("Lỗi free-fold", "RLCard vẫn cho phép fold khi check miễn phí; áp dụng dominated-action masking có thể triệt tiêu hoàn toàn free-fold và khôi phục khoảng 10–15 BB/100 cho dqn_selfplay."))
    story.append(bul("Greedy policy vs Nash equilibrium", "DQN tham lam không biểu diễn được mixed strategy tối ưu của Poker. Hướng phát triển trọng tâm là nâng cấp lên NFSP [4] hoặc Deep CFR kết hợp tăng ngân sách huấn luyện trên GPU."))

    story.append(Paragraph("Chương 6. Kết luận", s_h1))
    story.append(Paragraph(
        "Dự án đã hoàn tất trọn vẹn kế hoạch 4 tuần: chuẩn hóa môi trường Heads-up Limit Texas Hold’em, cài đặt và so "
        "sánh công bằng hai chế độ huấn luyện DQN (fixed và self-play), đánh giá tổng quát hóa trên 5 held-out "
        "opponents với 216.000 ván paired deals, hoàn thiện web simulator tương tác và 25/25 unit test đều đạt. Kết "
        "quả thực nghiệm làm rõ sự đánh đổi giữa khả năng khai thác đối thủ chặt của dqn_fixed và độ chống chịu trước "
        "đối thủ hung hăng của dqn_selfplay, đồng thời mở ra hướng cải tiến cụ thể sang NFSP và Deep CFR.",
        s_body,
    ))

    story.append(Paragraph("Tài liệu tham khảo", s_h1))
    for text, url in data["refs"]:
        story.append(Paragraph(f'{text}<a href="{url}" color="#215483">[Liên kết]</a>', s_ref))

    doc.build(story, onFirstPage=on_first_page, onLaterPages=on_later_pages)


def main():
    data = build_report_data()
    docx_out = Path("Bao_cao_tong_ket_Project1_Ta_Dinh_Quoc.docx")
    pdf_out = Path("Bao_cao_tong_ket_Project1_Ta_Dinh_Quoc.pdf")
    generate_docx(data, docx_out)
    generate_pdf(data, pdf_out)
    print(f"Generated {docx_out} ({docx_out.stat().st_size:,} bytes)")
    print(f"Generated {pdf_out} ({pdf_out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

import json
from pathlib import Path
from statistics import mean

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
        q_type = "Double DQN" if p["double_dqn"] else "DQN chuẩn"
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

    # Week 4 held-out tables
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
        ["Tuần 1", "Thiết lập môi trường, kiểm thử luật, xây dựng đối thủ đối chứng và bộ đánh giá cơ sở.", "Hoàn thành: HeadsUpLimitHoldem, 3 baseline, 9 kiểm thử đạt, 18.000 ván đối chứng (ket_qua_tuan_1.json)."],
        ["Tuần 2", "Triển khai DQN có lọc hành động hợp lệ, huấn luyện mô hình cơ sở với đối thủ cố định.", "Hoàn thành: dqn_agent.py, train.py, models/dqn_fixed.pt (100.000 ván), +8 kiểm thử (tổng 17 kiểm thử đạt)."],
        ["Tuần 3", "Triển khai self-play với kho phiên bản đóng băng, điều chỉnh siêu tham số và so sánh hai mô hình.", "Hoàn thành: 7 cấu hình tuning (350.000 ván), models/dqn_selfplay.pt (20 snapshot), 42.000 ván đánh giá (ket_qua_tuan_2.json)."],
        ["Tuần 4", "Đánh giá khả năng tổng quát hóa trên đối thủ chưa gặp, hoàn thiện giao diện chơi trực tiếp và báo cáo tổng kết.", "Hoàn thành: 5 đối thủ held-out, 156.000 ván kiểm thử trên tập seed riêng (ket_qua_tuan_4.json), giao diện web play_ui.py, tổng 25 kiểm thử đạt và báo cáo tổng kết."],
    ]

    mdp_rows = [
        ["Quan sát (State)", "Vectơ 72 phần tử nhị phân: 52 bit đánh dấu các lá bài đã quan sát (2 lá bài riêng + 0/3/4/5 lá bài chung) và 20 bit mã hóa số lần tăng cược (0..4) ở 4 vòng cược."],
        ["Hành động (Action)", "4 hành động rời rạc: call (0), raise (1), fold (2), check (3). Chỉ được chọn trong tập legal_actions do môi trường cung cấp."],
        ["Phần thưởng (Reward)", "0 ở các bước trung gian; phần thưởng ròng cuối ván theo đơn vị big blind (1 BB = 2 chip ảo). Tổng phần thưởng hai người bằng 0."],
        ["Môi trường (Env)", "Heads-up Limit Texas Hold’em (2 người chơi): small blind = 1 chip, big blind = 2 chip; mức cược 2 chip (preflop/flop) và 4 chip (turn/river); tối đa 4 lần tăng cược/vòng."],
    ]

    arch_rows = [
        ["poker_env.py", "Môi trường HeadsUpLimitHoldem tùy chỉnh trên RLCard 1.2.0 (thứ tự lượt heads-up, xóa lịch sử tăng cược đầu ván, chặn hành động sai luật)."],
        ["baselines.py", "Ba tác tử đối chứng tuần 1: random, check_call, raise_first."],
        ["dqn_agent.py", "Cài đặt QNetwork (MLP 72→256→256→4), ReplayBuffer và DQNAgent hỗ trợ DQN chuẩn / Double DQN với lọc hành động hợp lệ ở cả chọn hành động và mục tiêu TD."],
        ["train.py", "Quy trình huấn luyện hai chế độ fixed và selfplay cùng ngân sách 100.000 ván, lưu snapshot đóng băng và nhật ký JSON."],
        ["tune_selfplay.py", "Khảo sát song song 7 cấu hình tham số self-play (50.000 ván/cấu hình, thẩm định trên tập seed riêng [101, 203])."],
        ["heldout_opponents.py", "Bộ 5 đối thủ chưa gặp (held-out) theo sức mạnh bài và phong cách chơi: tight_passive, tight_aggressive, loose_passive, loose_aggressive, mixed_strength."],
        ["evaluate.py / evaluate_models.py / evaluate_heldout.py", "Bộ đánh giá theo lượt chia bài đối xứng (paired deals), đổi vị trí ghế, thống kê BB/100, độ lệch chuẩn mẫu, phân bố hành động và tỷ lệ free-fold."],
        ["play_ui.py", "Ứng dụng web mô phỏng tương tác (Python stdlib HTTP server + HTML/CSS/JS) cho phép người dùng chơi trực tiếp với AI và xem phân tích Q-values sau ván."],
        ["test_week1.py / test_dqn.py / test_week4.py", "25 kiểm thử tự động xác minh luật chơi, lọc hành động hợp lệ, không rò rỉ thông tin ẩn, tính tái lập và hoạt động giao diện HTTP API."],
    ]

    heldout_desc_rows = [
        ["tight_passive", "Chặt – thụ động (Rock/Nit). Chỉ tham gia với bài khởi đầu mạnh (Chen ≥ 0,40) và bài sau flop mạnh; chủ yếu check/call, chỉ raise khi bài rất mạnh."],
        ["tight_aggressive", "Chặt – chủ động (TAG). Chọn lọc bài kỹ như tight_passive nhưng chủ động raise mạnh với bài tốt và bài chờ (flush/straight draw), sẵn sàng bỏ bài yếu khi gặp áp lực."],
        ["loose_passive", "Rộng – thụ động (Calling Station). Chơi dải bài rộng, thường xuyên theo cược để xem bài chung và chỉ bỏ bài yếu trước nhiều lượt tăng cược liên tiếp."],
        ["loose_aggressive", "Rộng – hung hăng (LAG). Chơi dải bài rộng, tăng cược thường xuyên với bài trung bình-khá và có xác suất semi-bluff có kiểm soát theo seed."],
        ["mixed_strength", "Chiến lược hỗn hợp (Mixed). Ánh xạ sức mạnh bài và số lần raise hiện tại sang phân bố xác suất giữa raise / call-check / fold, khó bị khai thác bằng chiến lược cố định."],
    ]

    hyper_rows = [
        ["Kiến trúc mạng Q", "MLP 72 → 256 → 256 → 4 (kích hoạt ReLU), khởi tạo hạt giống độc lập"],
        ["Ngân sách huấn luyện", "100.000 ván/mô hình (seed 1001, đổi vị trí ghế 0/1 luân phiên 50/50)"],
        ["Hệ số chiết khấu / Batch / Buffer", "γ = 0,99; batch = 128; ReplayBuffer vòng = 100.000 mẫu; train_every = 4 bước"],
        ["Lịch khám phá ε-greedy", "Giảm tuyến tính từ 1,00 xuống 0,05 trong 150.000 bước hành động"],
        ["Tối ưu hóa & mạng mục tiêu", "Adam (lr = 1e-4), Smooth L1 Loss, grad_clip = 10,0; đồng bộ target mỗi 2.000 cập nhật"],
        ["Chế độ dqn_fixed", "Double DQN; mỗi ván chọn đều đối thủ từ {random, check_call, raise_first}"],
        ["Chế độ dqn_selfplay", "DQN chuẩn (chọn qua tuning); kho mixed (50 % bản mới nhất + 50 % bản cũ), lưu mỗi 5.000 ván (20 snapshot), giữ đối thủ 250 ván/chặng, ε đối thủ = 0,05"],
    ]

    seed_rows = [
        ["Huấn luyện chính thức", "1001", "100.000 ván/mô hình", "Huấn luyện dqn_fixed và dqn_selfplay (cùng ngân sách)."],
        ["Điều chỉnh tham số self-play", "2001", "50.000 ván × 7 cấu hình", "So sánh chiến lược kho mẫu, chu kỳ snapshot, lr và mục tiêu Q."],
        ["Thẩm định (Validation)", "[101, 203]", "2.000 ván/đối thủ/mốc", "Theo dõi đường học định kỳ và chọn cấu hình self-play tốt nhất."],
        ["Kiểm thử cơ sở (Tuần 1–2)", "[11, 29, 47]", "6.000 ván/cặp", "Đánh giá 3 cặp baseline (18.000 ván) và 7 cặp DQN (42.000 ván)."],
        ["Kiểm thử held-out (Tuần 4)", "[307, 409, 521]", "6.000 ván/cặp", "Đánh giá tổng quát hóa trước 5 đối thủ chưa gặp + đối đầu trực tiếp (156.000 ván)."],
    ]

    test_rows = [
        ["test_week1.py", "9", "Chia bài, đặt blind, che bài đối thủ, hành động hợp lệ, thứ tự lượt heads-up, mức & giới hạn tăng cược, xóa lịch sử cược đầu ván, kiểm tra 3 baseline và độ lặp lại evaluate.py."],
        ["test_dqn.py", "8", "Lọc hành động hợp lệ khi suy luận/khám phá và khi tính mục tiêu TD (DQN & Double DQN), ReplayBuffer vòng, lưu/nạp và clone đóng băng, không truy cập thông tin ẩn, smoke test hai chế độ huấn luyện."],
        ["test_week4.py", "8", "Thứ tự sức mạnh bài preflop/postflop, 5 đối thủ held-out chỉ dùng raw_obs và không free-fold, tính tất định và phân biệt hành vi, PokerSession ẩn bài đối thủ và chỉ mở Q-values sau ván, kiểm thử HTTP API."],
        ["Tổng cộng", "25", "Toàn bộ 25/25 ca kiểm thử tự động đều đạt (python -m unittest -v)."],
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


def add_body(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5.5)
    p.paragraph_format.line_spacing = 1.22
    r = p.add_run(text)
    style_run(r, size_pt=11.5, color=NAVY_RGB)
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
    r_txt = p.add_run(text)
    style_run(r_txt, size_pt=11.2, color=NAVY_RGB)
    return p


def add_formula(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    style_run(r, size_pt=11.0, italic=True, color=NAVY_RGB)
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
            r = p.add_run(str(val))
            style_run(r, size_pt=font_size_pt, bold=is_last_bold, color=NAVY_RGB)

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
    style_run(p.add_run("ỨNG DỤNG HỌC TĂNG CƯỜNG"), size_pt=17, bold=True)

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

    # ---------------- ABSTRACT & TOC SUMMARY ----------------
    add_chapter(doc, "Tóm tắt báo cáo", page_break=True)
    fx2, sp2, h2h2 = data["fx_w2"], data["sp_w2"], data["h2h_w2"]
    fx4_sum, sp4_sum, h2h4 = data["fx_sum"], data["sp_sum"], data["h2h_w4"]

    add_body(
        doc,
        "Báo cáo này tổng kết toàn bộ quá trình thiết kế, triển khai và đánh giá thực nghiệm hệ thống tác tử học tăng "
        "cường chơi biến thể Heads-up Limit Texas Hold’em (chỉ sử dụng chip ảo, 1 BB = 2 chip) trong khuôn khổ học "
        "phần Project 1. Dựa trên nền tảng RLCard 1.2.0 và PyTorch 2.15.0 (CPU), đề tài tùy chỉnh môi trường bảo đảm "
        "đúng luật heads-up, xây dựng tác tử Deep Q-Network (DQN) có cơ chế lọc hành động hợp lệ nghiêm ngặt ở cả khâu "
        "chọn hành động lẫn tính mục tiêu TD, đồng thời huấn luyện và so sánh hai mô hình cùng ngân sách 100.000 ván: "
        "huấn luyện với đối thủ cố định (dqn_fixed) và tự đấu với kho phiên bản đóng băng (dqn_selfplay)."
    )
    add_body(
        doc,
        "Để trả lời câu hỏi nghiên cứu liệu self-play có cải thiện khả năng tổng quát hóa trước các đối thủ chưa từng "
        "gặp so với huấn luyện cùng đối thủ cố định hay không, toàn bộ quy trình tách biệt hoàn toàn các tập hạt giống "
        "(seed) giữa huấn luyện (1001), điều chỉnh tham số (2001), thẩm định ([101, 203]), kiểm thử đối thủ cơ sở "
        "([11, 29, 47]) và kiểm thử trên 5 đối thủ held-out chưa từng gặp ([307, 409, 521]). Tổng khối lượng thực "
        "nghiệm đạt 200.000 ván huấn luyện chính thức, 350.000 ván khảo sát 7 cấu hình self-play và 216.000 ván đánh "
        "giá đối xứng đổi ghế (paired deals). Bên cạnh đó, dự án hoàn thiện giao diện web mô phỏng tương tác cho phép "
        "người dùng chơi trực tiếp với các mô hình AI và bộ 25 kiểm thử tự động đều đạt."
    )
    add_body(
        doc,
        f"Kết quả thực nghiệm cho thấy cả hai mô hình đều học được chiến lược vượt xa đối thủ ngẫu nhiên và đối thủ "
        f"thụ động. Trên nhóm đối thủ cơ sở, dqn_fixed đạt trung bình {fmt_num(data['fx_w2_avg'], 2, signed=True)} "
        f"BB/100 (thắng cả ba đối thủ), còn dqn_selfplay đạt {fmt_num(data['sp_w2_avg'], 2, signed=True)} BB/100 nhưng "
        f"vượt trội mạnh trước đối thủ hung hăng raise_first ({fmt_num(sp2['raise_first']['bb_per_100_mean'], 2, signed=True)} "
        f"so với {fmt_num(fx2['raise_first']['bb_per_100_mean'], 2, signed=True)} BB/100). Trên 5 đối thủ held-out "
        f"chưa từng gặp, cả hai mô hình cùng đạt kết quả dương trước 3/5 đối thủ (tight_passive, tight_aggressive, "
        f"mixed_strength) và vượt rõ random (−32,96 BB/100) lẫn check_call (−35,57 BB/100). Cụ thể, dqn_fixed đạt "
        f"trung bình cao hơn ({fmt_num(fx4_sum['avg_bb_per_100'], 2, signed=True)} so với "
        f"{fmt_num(sp4_sum['avg_bb_per_100'], 2, signed=True)} BB/100) nhờ lối cược dày khai thác tốt các đối thủ chặt, "
        f"trong khi dqn_selfplay giảm nhẹ mức thua ở hai đối thủ khó nhất là loose_passive và loose_aggressive "
        f"(trường hợp xấu nhất {fmt_num(sp4_sum['min_bb_per_100'], 2, signed=True)} so với "
        f"{fmt_num(fx4_sum['min_bb_per_100'], 2, signed=True)} BB/100 với phương sai thấp hơn hẳn). Đối đầu trực tiếp "
        f"qua cả hai tập seed kiểm thử (12.000 ván) cho thấy hai mô hình ngang sức nhau ({fmt_num(h2h2['bb_per_100_mean'], 2, signed=True)} "
        f"và {fmt_num(h2h4['bb_per_100_mean'], 2, signed=True)} BB/100). Phân tích sâu chỉ ra tỷ lệ bỏ bài khi check "
        f"miễn phí (free-fold) là nguyên nhân chính kéo giảm hiệu quả của dqn_selfplay."
    )

    # ---------------- CHAPTER 1 ----------------
    add_chapter(doc, "Chương 1. Giới thiệu đề tài", page_break=True)

    add_subhead(doc, "1.1. Lý do chọn đề tài")
    add_body(
        doc,
        "Học tăng cường (Reinforcement Learning – RL) là nhánh quan trọng của học máy, trong đó tác tử học cách ra "
        "quyết định tuần tự thông qua tương tác trực tiếp với môi trường nhằm tối đa hóa tổng phần thưởng kỳ vọng dài "
        "hạn [5]. Khác với học có giám sát vốn yêu cầu tập nhãn đúng cho từng trạng thái, học tăng cường đặc biệt phù "
        "hợp với các bài toán trò chơi chiến lược mà lời giải tối ưu không dễ liệt kê tường minh."
    )
    add_body(
        doc,
        "Poker nói chung và Texas Hold’em nói riêng là chuẩn thử nghiệm kinh điển cho trí tuệ nhân tạo trong trò chơi "
        "thông tin không hoàn hảo (Imperfect-Information Games). Người chơi không quan sát được bài riêng của đối thủ, "
        "chịu tác động của yếu tố ngẫu nhiên khi chia bài và phải ra quyết định dựa trên cả sức mạnh bài hiện có lẫn "
        "lịch sử đặt cược. Việc xây dựng tác tử chơi Heads-up Limit Texas Hold’em bằng Deep Q-Network (DQN) và đối "
        "chiếu hai cơ chế huấn luyện — đấu với đối thủ cố định và tự đấu (self-play) — giúp tiếp cận trọn vẹn bài toán "
        "từ mô hình hóa, triển khai thuật toán đến đánh giá khả năng tổng quát hóa."
    )

    add_subhead(doc, "1.2. Mục tiêu, phạm vi và câu hỏi nghiên cứu")
    add_bullet(doc, "Phạm vi trò chơi", "Biến thể Heads-up Limit Texas Hold’em hai người chơi, mức tăng cược cố định, chỉ sử dụng chip ảo (1 BB = 2 chip), không liên quan đến giao dịch tiền thật.")
    add_bullet(doc, "Mục tiêu thuật toán", "Triển khai DQN bằng PyTorch với cơ chế lọc hành động hợp lệ và chỉ sử dụng thông tin người chơi được phép quan sát; huấn luyện hai mô hình cùng ngân sách 100.000 ván theo hai chế độ (đối thủ cố định và self-play với kho phiên bản đã lưu).")
    add_bullet(doc, "Câu hỏi nghiên cứu", "Huấn luyện bằng self-play có giúp tác tử chơi tốt hơn trước các đối thủ có chiến lược chưa từng gặp so với huấn luyện bằng đối thủ cố định không?")
    add_bullet(doc, "Sản phẩm bàn giao", "Môi trường đã kiểm thử, mã nguồn huấn luyện/đánh giá tái lập được, bộ 5 đối thủ kiểm thử held-out, giao diện mô phỏng trực quan cho phép người dùng chơi trực tiếp với AI, bộ kiểm thử tự động và báo cáo tổng kết thực nghiệm.")

    add_subhead(doc, "1.3. Tổng kết tiến độ thực hiện 4 tuần")
    add_body(
        doc,
        "Toàn bộ các hạng mục trong bản đề xuất 4 tuần đã được thực hiện đầy đủ, kiểm thử tự động và ghi nhận bằng "
        "dữ liệu định lượng tái lập được như tổng hợp ở Bảng 1.1."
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
        "Trong Heads-up Limit Texas Hold’em, hai người chơi thi đấu trực tiếp qua bốn vòng cược: preflop (0 lá bài "
        "chung), flop (3 lá), turn (4 lá) và river (5 lá). Đầu mỗi ván, mỗi người được chia 2 lá bài riêng úp. Người "
        "giữ nút chia bài (button) đặt cược bắt buộc nhỏ (small blind = 1 chip) và hành động trước ở preflop; người "
        "còn lại đặt cược bắt buộc lớn (big blind = 2 chip) và hành động trước ở cả ba vòng sau (flop, turn, river) "
        "theo chuẩn luật heads-up [7]. Hai vị trí luân phiên nhau qua từng ván để bảo đảm công bằng."
    )
    add_body(
        doc,
        "Mức tăng cược cố định bằng 1 đơn vị cược nhỏ (2 chip = 1 BB) ở preflop và flop, tăng gấp đôi thành 1 đơn vị "
        "cược lớn (4 chip = 2 BB) ở turn và river; mỗi vòng giới hạn tối đa 4 lần tăng cược [6]. Tại mỗi lượt, người "
        "chơi chọn một trong các hành động hợp lệ thuộc {call, raise, fold, check}. Ván kết thúc ngay nếu một người "
        "fold; ngược lại, sau vòng river hai bên so tổ hợp 5 lá mạnh nhất từ 7 lá (2 bài riêng + 5 bài chung) để phân "
        "định thắng thua hoặc chia pot khi hòa."
    )

    add_subhead(doc, "2.2. Mô hình hóa trò chơi đối kháng thông tin không hoàn hảo")
    add_body(
        doc,
        "Bài toán được mô hình hóa như một trò chơi đối kháng tổng bằng 0 có thông tin không hoàn hảo (zero-sum "
        "imperfect-information game). Từ góc nhìn của tác tử học tăng cường đang đối đầu với một đối thủ cố định trong "
        "từng chặng, tương tác được xấp xỉ thành tiến trình ra quyết định Markov bán quan sát (POMDP), trong đó đối "
        "thủ đóng vai trò một phần động lực của môi trường. Bảng 2.1 trình bày ánh xạ bốn thành phần cốt lõi trong "
        "RLCard 1.2.0 [1, 6]."
    )
    add_styled_table(
        doc,
        ["Thành phần", "Mô tả kỹ thuật trong hệ thống"],
        data["mdp_rows"],
        [3.6, 13.0],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=9.2,
    )
    add_caption(doc, "Bảng 2.1. Mô hình hóa bài toán Heads-up Limit Texas Hold’em cho học tăng cường.")

    add_subhead(doc, "2.3. Deep Q-Network, Double DQN và mặt nạ hành động hợp lệ")
    add_body(
        doc,
        "Deep Q-Network (DQN) [2] sử dụng mạng nơ-ron Q(s, a; θ) để xấp xỉ hàm giá trị hành động tối ưu từ vectơ quan "
        "sát s ∈ R^72. Để ổn định huấn luyện với bộ xấp xỉ phi tuyến, DQN kết hợp hai kỹ thuật nền tảng: bộ nhớ trải "
        "nghiệm (Experience Replay) giúp phá vỡ tương quan thời gian giữa các bước liên tiếp và mạng mục tiêu (Target "
        "Network) có tham số θ⁻ được đồng bộ định kỳ từ θ."
    )
    add_body(
        doc,
        "Trong Poker, tập hành động hợp lệ A(s) ⊆ {0, 1, 2, 3} thay đổi theo ngữ cảnh (ví dụ không thể check khi đang "
        "phải theo cược, không thể raise khi đã chạm trần 4 lần tăng cược). Do đó, cơ chế mặt nạ hành động hợp lệ "
        "(legal-action masking) bắt buộc phải áp dụng ở cả bước chọn hành động lẫn bước tính mục tiêu Bellman:"
    )
    add_formula(
        doc,
        "a* = argmax_{a ∈ A(s)} Q(s, a; θ)    (với Q(s, a) = −∞ nếu a ∉ A(s))"
    )
    add_formula(
        doc,
        "y_DQN = r + γ · (1 − d) · max_{a' ∈ A(s')} Q(s', a'; θ⁻)"
    )
    add_formula(
        doc,
        "y_DDQN = r + γ · (1 − d) · Q(s', argmax_{a' ∈ A(s')} Q(s', a'; θ); θ⁻)"
    )
    add_body(
        doc,
        "Trong đó d ∈ {0, 1} đánh dấu trạng thái kết thúc ván (khi d = 1, thành phần bootstrap được gán bằng 0 tuyệt "
        "đối ngay cả khi A(s') rỗng). Double DQN [3] tách bước chọn hành động tối ưu (dùng mạng trực tuyến θ) khỏi "
        "bước đánh giá giá trị (dùng mạng mục tiêu θ⁻) nhằm giảm thiên lệch ước lượng quá mức (overestimation bias). "
        "Hàm mất mát áp dụng là Smooth L1 (Huber) trên sai số TD δ = y − Q(s, a; θ) kết hợp cắt chuẩn gradient để "
        "hạn chế dao động trước phương sai phần thưởng lớn của Poker."
    )

    add_subhead(doc, "2.4. Tự đấu (Self-Play) với kho phiên bản đóng băng")
    add_body(
        doc,
        "Khi huấn luyện chỉ với tập đối thủ cố định, tác tử dễ hội tụ về chiến lược khai thác cục bộ (exploitative) "
        "phụ thuộc mạnh vào thói quen của nhóm đối thủ đó và có nguy cơ suy giảm trước các chiến lược lạ. Ngược lại, "
        "huấn luyện tự đấu (self-play) cho tác tử liên tục đối đầu với chính mình để tự sinh chương trình học thích "
        "nghi mà không cần gán nhãn hay thiết kế đối thủ thủ công [4]."
    )
    add_body(
        doc,
        "Tuy nhiên, tự đấu thuần túy chỉ với bản sao mới nhất (naive latest self-play) thường gặp hiện tượng môi trường "
        "phi dừng (non-stationary) và quên thảm khốc (catastrophic forgetting), khiến chiến lược quay vòng mà không "
        "cải thiện vững chắc. Để khắc phục, đề tài triển khai cơ chế kho phiên bản đóng băng (frozen snapshot pool): "
        "định kỳ sau mỗi snapshot_interval ván, trọng số hiện tại được sao chép đóng băng vào kho (giới hạn 20 bản); "
        "ở mỗi chặng 250 ván, một đối thủ được rút từ kho theo tỷ lệ trộn (mixed: 50 % bản mới nhất + 50 % ngẫu nhiên "
        "các bản cũ) và giữ cố định trong suốt chặng kèm nhiễu thăm dò nhỏ ε_opp = 0,05 nhằm giảm biến động và mở rộng "
        "độ phủ không gian trạng thái."
    )

    # ---------------- CHAPTER 3 ----------------
    add_chapter(doc, "Chương 3. Thiết kế hệ thống và triển khai", page_break=True)

    add_subhead(doc, "3.1. Kiến trúc mã nguồn toàn dự án")
    add_body(
        doc,
        "Hệ thống được tổ chức theo hướng mô-đun rõ ràng trên Python 3.12, RLCard 1.2.0 và PyTorch 2.15.0 (CPU), bảo "
        "đảm tách biệt giữa môi trường, tác tử, huấn luyện, đánh giá, giao diện người dùng và kiểm thử tự động "
        "(Bảng 3.1)."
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
        "Trong tuần 1, kiểm tra trực tiếp lớp LimitholdemEnv mặc định của RLCard 1.2.0 phát hiện ba điểm cần hiệu chỉnh "
        "cho đúng luật Heads-up và an toàn thực nghiệm. Lớp HeadsUpLimitHoldem (poker_env.py) kế thừa LimitholdemEnv "
        "và khắc phục triệt để cả ba điểm:"
    )
    add_bullet(doc, "Xóa lịch sử tăng cược đầu ván", "RLCard mặc định tạo quan sát ban đầu trước khi đặt lại history_raise_nums, làm rò rỉ dữ liệu tăng cược của ván cũ sang đầu ván mới. HeadsUpLimitHoldem đặt lại mảng về [0, 0, 0, 0] trước super().reset().")
    add_bullet(doc, "Đúng thứ tự lượt heads-up", "Small blind đi trước ở preflop; ngay khi chuyển sang flop, turn và river, môi trường tự động chuyển lượt đi đầu cho big blind (1 − small_blind) nếu ván chưa kết thúc.")
    add_bullet(doc, "Chặn hành động sai luật", "Mọi hành động không nằm trong tập hành động hợp lệ lập tức phát sinh ngoại lệ ValueError thay vì bị môi trường âm thầm thay thế, ngăn lỗi ngầm trong cả tác tử RL lẫn giao diện người dùng.")

    add_subhead(doc, "3.3. Nhóm đối thủ cơ sở và bộ 5 đối thủ chưa gặp (Held-out)")
    add_body(
        doc,
        "Ba tác tử đối chứng cơ sở từ tuần 1 (baselines.py) gồm: random (chọn đều trong legal_actions), check_call "
        "(ưu tiên check → call → fold) và raise_first (ưu tiên raise → check → call → fold). Đây là nhóm đối thủ xuất "
        "hiện khi huấn luyện dqn_fixed và làm mốc tham chiếu cơ bản."
    )
    add_body(
        doc,
        "Trong tuần 4, nhằm đánh giá khách quan khả năng tổng quát hóa, đề tài xây dựng thêm 5 đối thủ chưa từng gặp "
        "(heldout_opponents.py) đại diện cho bốn phong cách kinh điển của người chơi Poker (Tight/Loose × "
        "Passive/Aggressive) cùng một chiến lược hỗn hợp ngẫu nhiên theo sức mạnh bài. Tất cả 5 đối thủ đều tuân thủ "
        "nghiêm ngặt hai nguyên tắc: (i) chỉ sử dụng thông tin hợp lệ trong raw_obs (2 lá bài riêng, bài chung hiện "
        "tại, số lần raise ở vòng hiện tại) và legal_actions, hoàn toàn không truy cập bài đối thủ; (ii) không bao "
        "giờ chọn fold khi check miễn phí. Sức mạnh bài preflop được lượng hóa theo công thức kiểu Chen chuẩn hóa về "
        "[0, 1], còn sức mạnh bài postflop kết hợp hạng bài thực (từ High Card đến Straight Flush, phân biệt top pair, "
        "overpair, cặp nằm sẵn trên bàn chung) với điểm thưởng cho các bài chờ thùng (flush draw) và sảnh hai đầu "
        "(open-ended straight draw) ở flop và turn. Mô tả từng đối thủ được tóm tắt ở Bảng 3.2."
    )
    add_styled_table(
        doc,
        ["Đối thủ held-out", "Đặc trưng chiến lược (hoàn toàn chưa gặp khi huấn luyện)"],
        data["heldout_desc_rows"],
        [3.4, 13.2],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=9.0,
    )
    add_caption(doc, "Bảng 3.2. Bộ 5 đối thủ kiểm thử chưa từng gặp (held-out) thiết kế trong tuần 4.")

    add_subhead(doc, "3.4. Triển khai tác tử DQN và hai chế độ huấn luyện")
    add_body(
        doc,
        "Tác tử DQNAgent (dqn_agent.py) nhận đầu vào là vectơ 72 chiều từ RLCard, đưa qua mạng MLP hai tầng ẩn "
        "(72 → 256 → 256 → 4, ReLU) và áp dụng mặt nạ −∞ cho các hành động bất hợp lệ. Trong train.py, mỗi ván chỉ thu "
        "thập mẫu chuyển trạng thái (s_t, a_t, r_t, s_{t+1}, mask_{t+1}, done) từ ghế của tác tử học (luân phiên ghế 0 "
        "và 1 sau mỗi ván) để bảo đảm cả hai chế độ dqn_fixed và dqn_selfplay sử dụng chính xác cùng ngân sách "
        "100.000 ván (seed 1001). Cấu hình siêu tham số chi tiết của hai mô hình chính thức trình bày tại Bảng 3.3."
    )
    add_styled_table(
        doc,
        ["Thành phần", "Cấu hình áp dụng"],
        data["hyper_rows"],
        [4.8, 11.8],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=9.0,
    )
    add_caption(doc, "Bảng 3.3. Cấu hình mạng và siêu tham số huấn luyện cho dqn_fixed và dqn_selfplay.")

    add_subhead(doc, "3.5. Giao diện mô phỏng tương tác cho người chơi")
    add_body(
        doc,
        "Đáp ứng yêu cầu sản phẩm trực quan trong đề xuất, mô-đun play_ui.py xây dựng ứng dụng web mô phỏng bàn chơi "
        "Heads-up Limit Texas Hold’em hoàn chỉnh chạy nội bộ bằng thư viện chuẩn Python (ThreadingHTTPServer) mà không "
        "phát sinh thêm thư viện phụ thuộc nặng. Người dùng chỉ cần chạy lệnh python play_ui.py và truy cập trình duyệt "
        "để thi đấu trực tiếp với dqn_selfplay, dqn_fixed hoặc bất kỳ tác tử đối chứng/held-out nào."
    )
    add_body(
        doc,
        "Phía máy chủ, lớp PokerSession dùng trực tiếp HeadsUpLimitHoldem nên mọi luật chia bài, luân phiên SB/BB, mức "
        "tăng cược, trần 4 lần raise và tính chip đều nhất quán 100 % với bộ thí nghiệm. Đặc biệt, API bảo vệ nghiêm "
        "ngặt nguyên tắc thông tin không hoàn hảo: hai lá bài riêng của AI luôn ở trạng thái úp (opponent_hand = null) "
        "trong suốt ván đấu và chỉ được lật khi hai bên đi tới showdown (vẫn giấu nếu ván kết thúc do fold). Các nút "
        "hành động (Fold, Check, Call, Raise cùng phím tắt F/X/C/R/N) được bật/tắt đúng theo legal_actions. Bảng phân "
        "tích Q-values của mô hình DQN theo từng vòng chỉ hiển thị sau khi ván kết thúc giúp người dùng quan sát cách "
        "AI ra quyết định mà không lộ thông tin giữa ván (Hình 1)."
    )
    add_figure(
        doc,
        Path("figures/giao_dien_poker.png"),
        15.8,
        "Hình 1. Giao diện mô phỏng web (play_ui.py) cho phép người dùng chơi trực tiếp với tác tử dqn_selfplay."
    )

    add_subhead(doc, "3.6. Hệ thống kiểm thử tự động")
    add_body(
        doc,
        "Chất lượng mã nguồn và tính đúng đắn của luật chơi, thuật toán cũng như giao diện được xác minh tự động qua "
        "25 ca kiểm thử unittest (Bảng 3.4). Tất cả 25 kiểm thử đều chạy nhanh trên CPU (~2,8 giây) và đạt 100 %."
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
    add_caption(doc, "Bảng 3.4. Tổng hợp hệ thống 25 kiểm thử tự động trên toàn bộ dự án.")

    # ---------------- CHAPTER 4 ----------------
    add_chapter(doc, "Chương 4. Thiết lập thực nghiệm và kết quả", page_break=True)

    add_subhead(doc, "4.1. Giao thức đánh giá và phân tách tập seed")
    add_body(
        doc,
        "Trong Poker, yếu tố may rủi của lượt chia bài tạo ra phương sai rất lớn. Để giảm phương sai và bảo đảm so "
        "sánh công bằng giữa các tác tử, toàn bộ các thí nghiệm đánh giá (evaluate.py, evaluate_models.py, "
        "evaluate_heldout.py) áp dụng kỹ thuật chia bài đối xứng (paired deals): với mỗi lượt chia bài ngẫu nhiên, cặp "
        "tác tử thi đấu hai ván liên tiếp có bộ bài y hệt nhưng hoán đổi vị trí ghế 0 và ghế 1. Mỗi seed chạy 1.000 "
        "lượt chia bài đối xứng (= 2.000 ván/seed); lặp trên 3 seed độc lập cho mỗi cặp đấu (= 6.000 ván/cặp)."
    )
    add_body(
        doc,
        "Chỉ số chính là số big blind thắng ròng trung bình trên 100 ván (BB/100 = 100 × tổng BB ròng / tổng số ván, "
        "với quy đổi cố định 1 BB = 2 chip ảo), báo cáo kèm độ lệch chuẩn mẫu (sample SD) qua 3 seed và tỷ lệ thắng "
        "(số ván phần thưởng dương chia tổng số ván). Toàn bộ tập seed được tách biệt tuyệt đối giữa các giai đoạn "
        "(Bảng 4.1) để loại trừ hoàn toàn rò rỉ dữ liệu kiểm thử."
    )
    add_styled_table(
        doc,
        ["Giai đoạn", "Seed sử dụng", "Quy mô", "Mục đích"],
        data["seed_rows"],
        [3.6, 2.7, 3.3, 7.0],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=8.8,
    )
    add_caption(doc, "Bảng 4.1. Phân tách tập hạt giống (seed) qua toàn bộ các giai đoạn thực nghiệm.")

    add_subhead(doc, "4.2. Kết quả đối chứng cơ sở (Tuần 1)")
    add_body(
        doc,
        "Bảng 4.2 tổng hợp kết quả đánh giá 3 cặp tác tử đối chứng tuần 1 trên tập seed [11, 29, 47] (18.000 ván, "
        "ket_qua_tuan_1.json). Kết quả đã được xác minh lặp lại chính xác 100 % sau khi hoàn thiện toàn bộ mã nguồn."
    )
    add_styled_table(
        doc,
        ["Tác tử", "Đối thủ", "Số ván", "BB/100", "Độ lệch chuẩn", "Tỷ lệ thắng"],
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
    add_caption(doc, "Bảng 4.2. Kết quả đánh giá đối chứng tuần 1 trên tập seed [11, 29, 47] (18.000 ván).")
    add_body(
        doc,
        "Tác tử random thua rất sâu trước cả check_call (−114,90 BB/100) lẫn raise_first (−286,50 BB/100) do thường "
        "xuyên tự bỏ bài một cách vô nghĩa. Giữa check_call và raise_first, cả hai đều không bao giờ bỏ bài nên luôn "
        "đi tới showdown với cùng lượng chip góp; khi hoán đổi vị trí trên cùng lượt chia bài đối xứng, phần thưởng "
        "hai lượt triệt tiêu chính xác thành 0,00 ± 0,00 BB/100."
    )

    add_subhead(doc, "4.3. Điều chỉnh tham số Self-Play và quá trình huấn luyện (Tuần 2 – 3)")
    add_body(
        doc,
        "Với dqn_fixed, thử nghiệm sơ bộ cho thấy lr = 5e-4 khiến giá trị Q dao động mạnh; khi hạ xuống lr = 1e-4 và "
        "đồng bộ target mỗi 2.000 cập nhật với Double DQN, mô hình học ổn định và đạt trung bình thẩm định "
        f"{fmt_num(data['fixed_log']['history'][-1]['val']['avg_bb_per_100'], 2, signed=True)} BB/100 ở mốc 100.000 ván."
    )
    add_body(
        doc,
        "Với dqn_selfplay, 7 cấu hình ứng viên được chạy khảo sát trong tune_selfplay.py (50.000 ván/cấu hình, seed "
        "2001, tổng 350.000 ván) và thẩm định trên tập seed riêng [101, 203] (Bảng 4.3). Bốn yếu tố được khảo sát gồm "
        "chiến lược chọn kho phiên bản (mixed / latest / uniform), chu kỳ lưu snapshot (2.000 / 5.000 / 10.000 ván), "
        "tốc độ học (1e-4 / 2e-4) và loại mục tiêu TD (Double DQN / DQN chuẩn)."
    )
    add_styled_table(
        doc,
        ["Cấu hình", "Kho mẫu", "Chu kỳ", "lr", "Mục tiêu Q", "TB BB/100", "Min BB/100", "vs raise_first"],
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
    add_caption(doc, "Bảng 4.3. Kết quả khảo sát 7 cấu hình tham số self-play (50.000 ván/cấu hình, thẩm định trên seeds [101, 203]).")
    add_body(
        doc,
        "Thí nghiệm rút ra ba nhận xét quan trọng: (i) kho mẫu mixed (50 % bản mới nhất + 50 % bản cũ) vượt trội so "
        "với latest và uniform về độ ổn định trường hợp xấu nhất; (ii) chu kỳ 5.000 ván cân bằng tốt nhất giữa tốc độ "
        "tiến hóa đối thủ và tính dừng của môi trường; (iii) trong self-play, DQN chuẩn có lọc hành động hợp lệ "
        "(sp_mixed_5k_std_lr1e4) vượt xa Double DQN (+71,80 so với +36,87 BB/100 trung bình, trường hợp xấu nhất "
        "−20,45 so với −27,15 BB/100) do Double DQN ước lượng quá thận trọng khi đối thủ cũng đang thay đổi. Cấu hình "
        "tốt nhất này được huấn luyện đủ 100.000 ván (seed 1001, 20 snapshot đã lưu) thành models/dqn_selfplay.pt. "
        "Hình 2 minh họa đường học của hai mô hình chính thức trong suốt 100.000 ván."
    )
    add_figure(
        doc,
        Path("figures/duong_hoc_tuan_2.png"),
        15.8,
        "Hình 2. Đường học trên tập seed thẩm định [101, 203] qua 100.000 ván của dqn_fixed và dqn_selfplay."
    )

    add_subhead(doc, "4.4. Đánh giá trên nhóm đối thủ cơ sở và đối đầu trực tiếp")
    add_body(
        doc,
        "Bảng 4.4 và Hình 3 tổng hợp kết quả đánh giá hai mô hình trên tập seed kiểm thử [11, 29, 47] gồm 7 cặp đấu "
        "(6.000 ván/cặp, tổng 42.000 ván, ket_qua_tuan_2.json). Cột cuối hiển thị tỷ lệ hành động của tác tử ở cột đầu "
        "(R: raise, C: call, Ch: check, F: fold)."
    )
    add_styled_table(
        doc,
        ["Tác tử", "Đối thủ", "Số ván", "BB/100", "Độ lệch chuẩn", "Tỷ lệ thắng", "Tỷ lệ hành động (%)"],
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
    add_caption(doc, "Bảng 4.4. Kết quả đánh giá hai mô hình DQN trước 3 đối thủ cơ sở và đối đầu trực tiếp (seeds [11, 29, 47]).")
    add_figure(
        doc,
        Path("figures/so_sanh_mo_hinh_tuan_2.png"),
        15.8,
        "Hình 3. So sánh hiệu quả BB/100 của dqn_fixed và dqn_selfplay trên nhóm đối thủ cơ sở và đối đầu trực tiếp."
    )
    add_body(
        doc,
        f"Trên nhóm đối thủ đã xuất hiện khi huấn luyện, dqn_fixed đạt trung bình {fmt_num(data['fx_w2_avg'], 2, signed=True)} "
        f"BB/100 và dương trước cả ba đối thủ (+231,08 trước random, +9,88 trước check_call, +2,28 trước raise_first) "
        f"nhờ lối chơi cược dày (tỷ lệ raise 63,3–72,1 %). Ngược lại, dù chưa từng gặp nhóm baseline khi huấn luyện, "
        f"dqn_selfplay vẫn thắng lớn random (+166,86 BB/100) và đặc biệt áp đảo raise_first với "
        f"+56,51 ± 27,00 BB/100 (cao hơn dqn_fixed hơn 54 BB/100), song thua nhẹ trước check_call (−12,14 BB/100). "
        f"Khi đối đầu trực tiếp, hai mô hình gần như cân bằng (+0,36 ± 9,30 BB/100 nghiêng nhẹ về dqn_selfplay)."
    )

    add_subhead(doc, "4.5. Đánh giá khả năng tổng quát hóa trên 5 đối thủ chưa gặp (Tuần 4)")
    add_body(
        doc,
        "Đây là thực nghiệm trung tâm nhằm kiểm chứng câu hỏi nghiên cứu. Cả hai mô hình dqn_fixed và dqn_selfplay "
        "(cùng 3 tác tử cơ sở để tham chiếu) được đánh giá trước toàn bộ 5 đối thủ held-out chưa từng xuất hiện trong "
        "huấn luyện trên tập seed giữ riêng hoàn toàn mới là [307, 409, 521] (6.000 ván/cặp, tổng 156.000 ván gồm "
        "cả cặp đối đầu trực tiếp, lưu tại ket_qua_tuan_4.json). Bảng 4.5 trình bày kết quả chi tiết kèm chỉ số chẩn "
        "đoán mới là tỷ lệ Free-Fold (tỷ lệ chọn fold trong các lượt mà check hợp lệ và hoàn toàn miễn phí)."
    )
    add_styled_table(
        doc,
        [
            "Đối thủ held-out",
            "dqn_fixed\nBB/100 ± SD",
            "dqn_fixed\nTỷ lệ thắng",
            "dqn_fixed\nFree-Fold",
            "dqn_selfplay\nBB/100 ± SD",
            "dqn_selfplay\nTỷ lệ thắng",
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
    add_caption(doc, "Bảng 4.5. So sánh khả năng tổng quát hóa giữa dqn_fixed và dqn_selfplay trên 5 đối thủ held-out (seeds [307, 409, 521], 6.000 ván/cặp).")

    add_body(
        doc,
        "Để đặt hiệu quả của hai mô hình RL trong bối cảnh đầy đủ hơn, Bảng 4.6 đối chiếu trực tiếp cả ba tác tử đối "
        "chứng tuần 1 với hai mô hình DQN trên cùng 5 đối thủ held-out và cùng tập seed [307, 409, 521]."
    )
    add_styled_table(
        doc,
        ["Tác tử", "TP", "TAG", "Mixed", "LP", "LAG", "TB BB/100", "Min BB/100"],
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
    add_caption(doc, "Bảng 4.6. So sánh tổng hợp BB/100 của 3 baseline và 2 mô hình DQN trên 5 đối thủ chưa gặp (TP: tight_passive, TAG: tight_aggressive, LP: loose_passive, LAG: loose_aggressive).")

    add_figure(
        doc,
        Path("figures/ket_qua_heldout_tuan_4.png"),
        15.8,
        "Hình 4. Hiệu quả BB/100 trên 5 đối thủ chưa gặp và chỉ số tổng hợp trên tập seed giữ riêng [307, 409, 521]."
    )

    add_body(
        doc,
        "Bảng 4.7 và Hình 5 phân tích sâu cấu trúc hành động của hai mô hình khi đối đầu nhóm đối thủ held-out, lý "
        "giải cơ chế dẫn đến sự khác biệt hiệu năng giữa dqn_fixed và dqn_selfplay."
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
    add_caption(doc, "Bảng 4.7. Phân bố hành động trung bình và tỷ lệ bỏ bài khi check miễn phí (Free-Fold) trước 5 đối thủ held-out.")

    add_figure(
        doc,
        Path("figures/phan_bo_hanh_dong_tuan_4.png"),
        15.8,
        "Hình 5. Phân bố hành động trung bình và tỷ lệ bỏ bài bất hợp lý (Free-Fold) theo từng đối thủ held-out."
    )

    add_subhead(doc, "4.6. Trả lời câu hỏi nghiên cứu")
    add_body(
        doc,
        "Tổng hợp dữ liệu từ cả hai tập kiểm thử độc lập ([11, 29, 47] và [307, 409, 521]) cho phép trả lời câu hỏi "
        "nghiên cứu một cách khách quan và đa chiều: Trong ngân sách 100.000 ván với kiến trúc MLP-DQN trên vectơ "
        "quan sát 72 chiều, self-play KHÔNG tự động vượt trội về điểm trung bình BB/100 trước mọi đối thủ chưa gặp, "
        "nhưng mang lại lợi ích rõ rệt về tính chống chịu trước các đối thủ hung hăng và rủi ro trường hợp xấu nhất:"
    )
    add_bullet(
        doc,
        "So với các đối thủ cơ sở yếu",
        f"Cả hai mô hình DQN đều vượt xa random (−32,96 BB/100) và check_call (−35,57 BB/100) trên tập held-out, đạt lợi nhuận dương trước 3/5 đối thủ chưa gặp (tight_passive, tight_aggressive, mixed_strength)."
    )
    add_bullet(
        doc,
        "Điểm trung bình trước nhóm đối thủ chặt",
        f"dqn_fixed đạt điểm trung bình 5 đối thủ held-out tốt hơn ({fmt_num(fx4_sum['avg_bb_per_100'], 2, signed=True)} so với {fmt_num(sp4_sum['avg_bb_per_100'], 2, signed=True)} BB/100). Nguyên nhân là dqn_fixed học được phong cách cược cực dày (raise trung bình 67,3 %), vô tình trùng khớp với chiến lược gây áp lực mạnh giúp khai thác rất hiệu quả các đối thủ chơi chặt sẵn sàng bỏ bài yếu (tương tự việc raise_first đạt tới +56,18 và +69,33 BB/100 trước tight_passive và mixed_strength)."
    )
    add_bullet(
        doc,
        "Tính chống chịu trước đối thủ rộng và hung hăng",
        f"Ngược lại, trước các đối thủ khó nhất (loose_passive và loose_aggressive — những đối thủ trừng phạt nặng lối đánh cược bừa), dqn_selfplay đều thua ít hơn dqn_fixed (−26,32 so với −28,93 BB/100 trước LP; −71,00 ± 1,81 so với −75,02 ± 8,92 BB/100 trước LAG, với độ biến động thấp hơn gần 5 lần). Kết quả này nhất quán với tuần 2 khi dqn_selfplay thắng vượt trội raise_first (+56,51 so với +2,28 BB/100) dù chưa từng thấy đối thủ này lúc huấn luyện."
    )
    add_bullet(
        doc,
        "Đối đầu trực tiếp nhất quán qua hai tập seed",
        f"Trên cả hai tập seed kiểm thử độc lập (tổng 12.000 ván đối đầu trực tiếp), dqn_selfplay và dqn_fixed hoàn toàn ngang ngửa nhau: {fmt_num(h2h2['bb_per_100_mean'], 2, signed=True)} ± {fmt_num(h2h2['bb_per_100_sample_sd'], 2)} BB/100 ở [11, 29, 47] và {fmt_num(h2h4['bb_per_100_mean'], 2, signed=True)} ± {fmt_num(h2h4['bb_per_100_sample_sd'], 2)} BB/100 ở [307, 409, 521]."
    )
    add_bullet(
        doc,
        "Nguyên nhân kìm hãm dqn_selfplay",
        "Phép đo chẩn đoán Free-Fold phát hiện một lỗi học quan trọng: khi check miễn phí, dqn_selfplay vẫn bỏ bài tới 6,2 %–10,7 % số lượt (trung bình 8,95 %), cao hơn gấp đôi dqn_fixed (3,86 %). Hành động bị chi phối chặt (strictly dominated) này trực tiếp làm thất thoát ước tính 10–15 BB/100 và giải thích phần lớn khoảng cách trung bình giữa hai mô hình."
    )

    # ---------------- CHAPTER 5 ----------------
    add_chapter(doc, "Chương 5. Thảo luận, hạn chế và hướng phát triển", page_break=True)

    add_subhead(doc, "5.1. Phân tích các hạn chế của phương pháp hiện tại")
    add_bullet(
        doc,
        "Giới hạn của biểu diễn quan sát 72 chiều trong RLCard",
        "Vectơ 52 bit đầu của RLCard gộp chung cả 2 lá bài riêng lẫn 3–5 lá bài chung vào cùng một mặt nạ nhị phân. Khi không tách riêng bài riêng và bài chung (cũng như thiếu đặc trưng vị trí ghế, kích thước pot và lịch sử hành động theo từng người), mạng MLP nhỏ gặp khó khăn trong việc phân biệt các tình huống tinh tế như sở hữu đôi trên tay so với đôi có sẵn trên bàn, dẫn tới cả hai mô hình DQN đều còn thua sâu trước loose_aggressive (−71 đến −75 BB/100)."
    )
    add_bullet(
        doc,
        "Hành động fold hợp lệ khi check miễn phí",
        "RLCard vẫn đưa fold vào danh sách legal_actions ngay cả khi người chơi có thể check với chi phí 0 chip. Dưới ảnh hưởng nhiễu ước lượng Q trong self-play, mô hình thỉnh thoảng gán Q(fold) > Q(check) ở các trạng thái ít gặp, gây ra tỷ lệ free-fold tới 8,95 % ở dqn_selfplay."
    )
    add_bullet(
        doc,
        "Bản chất chiến lược thuần của DQN trong trò chơi thông tin không hoàn hảo",
        "DQN đánh giá theo chính sách tham lam tất định (argmax Q), trong khi cân bằng Nash của Poker đòi hỏi chiến lược hỗn hợp (mixed strategy) để cân bằng giữa cược giá trị (value bet) và hù dọa (bluff). Một tác tử chơi thuần dễ bị đối thủ chọn lọc khai thác nếu lặp lại cùng hành động tại cùng trạng thái."
    )
    add_bullet(
        doc,
        "Ngân sách huấn luyện và tài nguyên CPU",
        "Mỗi mô hình được huấn luyện trong 100.000 ván trên CPU (~4,6–8,7 phút/mô hình). Dù đủ để chứng minh hội tụ và so sánh công bằng hai chế độ, con số này vẫn nhỏ so với không gian trạng thái lớn của Heads-up Limit Texas Hold’em (thường cần hàng triệu ván để tinh chỉnh chiến lược postflop)."
    )

    add_subhead(doc, "5.2. Hướng phát triển tiếp theo")
    add_bullet(
        doc,
        "Cải tiến biểu diễn trạng thái",
        "Tách riêng kênh mã hóa bài riêng (52 bit) và bài chung theo từng vòng flop/turn/river, bổ sung kích thước pot, vị trí SB/BB và chuỗi hành động đối thủ để mạng nơ-ron nhận diện chính xác sức mạnh tương đối của bài."
    )
    add_bullet(
        doc,
        "Khử hành động bị chi phối chặt (Dominated-Action Masking)",
        "Loại bỏ fold khỏi tập hành động ứng viên khi check hợp lệ (giữ nguyên luật môi trường) nhằm triệt tiêu hoàn toàn lỗi free-fold mà không cần thay đổi môi trường RLCard."
    )
    add_bullet(
        doc,
        "Chuyển sang thuật toán học chiến lược hỗn hợp cho IIG",
        "Áp dụng Neural Fictitious Self-Play (NFSP) [4] kết hợp DQN với mạng chính sách trung bình (Average Policy Network), hoặc Deep Counterfactual Regret Minimization (Deep CFR) để hội tụ gần cân bằng Nash và chống khai thác tốt hơn trước các đối thủ hung hăng như LAG."
    )
    add_bullet(
        doc,
        "Mở rộng huấn luyện và tính năng giao diện",
        "Tăng quy mô huấn luyện đa tiến trình/GPU lên 1–5 triệu ván, bổ sung đánh giá khả năng bị khai thác (exploitability) và mở rộng giao diện web hỗ trợ lưu lịch sử ván đấu dạng hand-history chuẩn để phân tích sau trận."
    )

    # ---------------- CHAPTER 6 ----------------
    add_chapter(doc, "Chương 6. Kết luận")
    add_body(
        doc,
        "Đề tài Project 1 đã hoàn thành đầy đủ tất cả các mục tiêu đề ra trong kế hoạch 4 tuần: xây dựng môi trường "
        "Heads-up Limit Texas Hold’em đúng luật trên RLCard 1.2.0; triển khai tác tử Deep Q-Network có lọc hành động "
        "hợp lệ bằng PyTorch; huấn luyện, tinh chỉnh và so sánh công bằng hai mô hình dqn_fixed và dqn_selfplay cùng "
        "ngân sách 100.000 ván; thiết kế bộ 5 đối thủ held-out chưa từng gặp và thực hiện đánh giá đối xứng quy mô "
        "lớn (tổng 216.000 ván kiểm thử trên các tập seed độc lập); xây dựng giao diện mô phỏng web trực quan cho phép "
        "người dùng chơi trực tiếp với AI; đồng thời xác minh toàn hệ thống bằng 25 kiểm thử tự động đều đạt."
    )
    add_body(
        doc,
        "Thực nghiệm khẳng định tác tử học tăng cường có thể tự học chiến lược hiệu quả từ phần thưởng cuối ván mà "
        "không cần luật thủ công, vượt trội rõ rệt các đối thủ đối chứng cơ sở. Quan trọng hơn, kết quả so sánh trên "
        "5 đối thủ held-out chỉ ra sự đánh đổi có ý nghĩa khoa học: huấn luyện với đối thủ cố định đạt trung bình cao "
        "hơn nhờ lối đánh cược dày phù hợp khai thác các đối thủ chặt, trong khi tự đấu với kho phiên bản đóng băng "
        "tạo ra chiến lược cân bằng hơn, chống chịu tốt hơn trước các đối thủ hung hăng (raise_first, loose_aggressive) "
        "và giảm mạnh độ biến động ở trường hợp xấu nhất. Các phát hiện chẩn đoán như lỗi free-fold và giới hạn biểu "
        "diễn 72 chiều đặt nền tảng trực tiếp cho việc nghiên cứu các thuật toán cân bằng Nash như NFSP hay Deep CFR "
        "ở các giai đoạn tiếp theo."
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
        title="Báo cáo tổng kết Project 1 - Ứng dụng học tăng cường trong xây dựng agent chơi Poker",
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
    s_body = ParagraphStyle("body", fontName="LibSerif", fontSize=10.8, leading=14.6, alignment=TA_JUSTIFY, spaceAfter=5, textColor=RL_NAVY)
    s_bul = ParagraphStyle("bul", fontName="LibSerif", fontSize=10.6, leading=14.2, alignment=TA_JUSTIFY, leftIndent=18, firstLineIndent=-10, spaceAfter=3.8, textColor=RL_NAVY)
    s_form = ParagraphStyle("form", fontName="LibSerif-Italic", fontSize=10.5, leading=14, alignment=TA_CENTER, spaceBefore=2, spaceAfter=5, textColor=RL_NAVY)
    s_cap = ParagraphStyle("cap", fontName="LibSerif-Italic", fontSize=9.3, leading=12.5, alignment=TA_CENTER, spaceBefore=2, spaceAfter=7, textColor=RL_MUTED)
    s_ref = ParagraphStyle("ref", fontName="LibSerif", fontSize=9.8, leading=13.5, alignment=TA_LEFT, spaceAfter=3.5, textColor=RL_NAVY)

    s_th_c = ParagraphStyle("thc", fontName="LibSerif-Bold", fontSize=8.3, leading=10.5, alignment=TA_CENTER, textColor=RL_NAVY)
    s_th_l = ParagraphStyle("thl", fontName="LibSerif-Bold", fontSize=8.3, leading=10.5, alignment=TA_LEFT, textColor=RL_NAVY)
    s_td_c = ParagraphStyle("tdc", fontName="LibSerif", fontSize=8.2, leading=10.6, alignment=TA_CENTER, textColor=RL_NAVY)
    s_td_l = ParagraphStyle("tdl", fontName="LibSerif", fontSize=8.2, leading=10.6, alignment=TA_LEFT, textColor=RL_NAVY)
    s_td_cb = ParagraphStyle("tdcb", fontName="LibSerif-Bold", fontSize=8.2, leading=10.6, alignment=TA_CENTER, textColor=RL_NAVY)
    s_td_lb = ParagraphStyle("tdlb", fontName="LibSerif-Bold", fontSize=8.2, leading=10.6, alignment=TA_LEFT, textColor=RL_NAVY)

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
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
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

    def bul(lead, text):
        return Paragraph(f'<font color="#215483"><b>•</b></font>  <b>{lead}:</b> {text}', s_bul)

    story = []
    # Cover
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph("ĐẠI HỌC BÁCH KHOA HÀ NỘI", s_uni))
    story.append(Paragraph("TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG", s_uni))
    story.append(Spacer(1, 3.6 * cm))
    story.append(Paragraph("BÁO CÁO TỔNG KẾT PROJECT 1", s_title))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("BÁO CÁO HOÀN CHỈNH (TUẦN 1 – TUẦN 4)", s_sub))
    story.append(Spacer(1, 1.3 * cm))
    story.append(Paragraph("ỨNG DỤNG HỌC TĂNG CƯỜNG", s_topic))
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

    fx2, sp2, h2h2 = data["fx_w2"], data["sp_w2"], data["h2h_w2"]
    fx4_sum, sp4_sum, h2h4 = data["fx_sum"], data["sp_sum"], data["h2h_w4"]

    # Abstract
    story.append(Paragraph("Tóm tắt báo cáo", s_h1))
    story.append(Paragraph(
        "Báo cáo này tổng kết toàn bộ quá trình thiết kế, triển khai và đánh giá thực nghiệm hệ thống tác tử học tăng "
        "cường chơi biến thể Heads-up Limit Texas Hold’em (chỉ sử dụng chip ảo, 1 BB = 2 chip) trong khuôn khổ học "
        "phần Project 1. Dựa trên nền tảng RLCard 1.2.0 và PyTorch 2.15.0 (CPU), đề tài tùy chỉnh môi trường bảo đảm "
        "đúng luật heads-up, xây dựng tác tử Deep Q-Network (DQN) có cơ chế lọc hành động hợp lệ nghiêm ngặt ở cả khâu "
        "chọn hành động lẫn tính mục tiêu TD, đồng thời huấn luyện và so sánh hai mô hình cùng ngân sách 100.000 ván: "
        "huấn luyện với đối thủ cố định (dqn_fixed) và tự đấu với kho phiên bản đóng băng (dqn_selfplay).",
        s_body,
    ))
    story.append(Paragraph(
        f"Tổng khối lượng thực nghiệm gồm 200.000 ván huấn luyện chính thức, 350.000 ván khảo sát 7 cấu hình self-play "
        f"và 216.000 ván đánh giá đối xứng đổi ghế trên các tập seed độc lập. Trên 5 đối thủ chưa từng gặp (held-out, "
        f"seeds [307, 409, 521]), cả hai mô hình đều đạt lợi nhuận dương trước 3/5 đối thủ và vượt xa random "
        f"(−32,96 BB/100) lẫn check_call (−35,57 BB/100). dqn_fixed đạt trung bình tốt hơn "
        f"({fmt_num(fx4_sum['avg_bb_per_100'], 2, signed=True)} so với {fmt_num(sp4_sum['avg_bb_per_100'], 2, signed=True)} BB/100) "
        f"nhờ lối đánh cược dày khai thác đối thủ chặt, trong khi dqn_selfplay chống chịu tốt hơn trước các đối thủ "
        f"rộng/hung hăng (trường hợp xấu nhất {fmt_num(sp4_sum['min_bb_per_100'], 2, signed=True)} so với "
        f"{fmt_num(fx4_sum['min_bb_per_100'], 2, signed=True)} BB/100; thắng raise_first +56,51 BB/100). Đối đầu trực "
        f"tiếp qua 12.000 ván hai mô hình ngang sức ({fmt_num(h2h2['bb_per_100_mean'], 2, signed=True)} và "
        f"{fmt_num(h2h4['bb_per_100_mean'], 2, signed=True)} BB/100).",
        s_body,
    ))

    # Chapter 1
    story.append(PageBreak())
    story.append(Paragraph("Chương 1. Giới thiệu đề tài", s_h1))
    story.append(Paragraph("1.1. Lý do chọn đề tài", s_h2))
    story.append(Paragraph(
        "Học tăng cường (RL) cho phép tác tử tự học chiến lược ra quyết định thông qua tương tác môi trường và phần "
        "thưởng dài hạn [5]. Poker là chuẩn thử nghiệm tiêu biểu cho trò chơi đối kháng có thông tin không hoàn hảo, "
        "nơi tác tử phải hành động dưới sự bất định về bài đối thủ và lịch sử cược. Xây dựng tác tử Heads-up Limit "
        "Texas Hold’em bằng DQN và so sánh chế độ huấn luyện với đối thủ cố định so với tự đấu (self-play) giúp tiếp "
        "cận toàn diện bài toán RL từ mô hình hóa đến kiểm chứng tổng quát hóa.",
        s_body,
    ))
    story.append(Paragraph("1.2. Mục tiêu, phạm vi và câu hỏi nghiên cứu", s_h2))
    story.append(bul("Phạm vi trò chơi", "Heads-up Limit Texas Hold’em hai người chơi, mức cược cố định, chỉ dùng chip ảo (1 BB = 2 chip)."))
    story.append(bul("Mục tiêu thuật toán", "Triển khai DQN bằng PyTorch có lọc hành động hợp lệ, chỉ dùng thông tin quan sát được; so sánh dqn_fixed và dqn_selfplay cùng ngân sách 100.000 ván."))
    story.append(bul("Câu hỏi nghiên cứu", "Huấn luyện bằng self-play có giúp tác tử chơi tốt hơn trước các đối thủ có chiến lược chưa từng gặp so với huấn luyện bằng đối thủ cố định không?"))
    story.append(bul("Sản phẩm", "Môi trường chuẩn hóa, mã nguồn huấn luyện/đánh giá tái lập, bộ 5 đối thủ held-out, giao diện web chơi trực tiếp với AI, 25 kiểm thử tự động và báo cáo tổng kết."))

    story.append(Paragraph("1.3. Tổng kết tiến độ thực hiện 4 tuần", s_h2))
    story.append(make_table(
        ["Giai đoạn", "Kế hoạch theo đề xuất", "Kết quả đã hoàn thành và xác minh"],
        data["plan_rows"],
        [2.0, 6.2, 8.4],
        ["C", "L", "L"],
    ))
    story.append(Paragraph("Bảng 1.1. Đối chiếu kế hoạch 4 tuần trong đề xuất với kết quả hoàn thành thực tế.", s_cap))

    # Chapter 2
    story.append(PageBreak())
    story.append(Paragraph("Chương 2. Cơ sở lý thuyết và mô hình hóa bài toán", s_h1))
    story.append(Paragraph("2.1. Luật chơi và mô hình hóa bài toán", s_h2))
    story.append(Paragraph(
        "Mỗi ván Heads-up Limit Texas Hold’em gồm 4 vòng cược (preflop, flop, turn, river). Small blind (1 chip) hành "
        "động trước ở preflop; big blind (2 chip) hành động trước ở flop, turn và river [7]. Mức cược cố định là 2 chip "
        "ở hai vòng đầu và 4 chip ở hai vòng sau, giới hạn 4 lần tăng cược mỗi vòng [6]. Bảng 2.1 tóm tắt mô hình hóa "
        "bài toán học tăng cường.",
        s_body,
    ))
    story.append(make_table(["Thành phần", "Mô tả kỹ thuật trong hệ thống"], data["mdp_rows"], [3.6, 13.0], ["L", "L"]))
    story.append(Paragraph("Bảng 2.1. Mô hình hóa bài toán Heads-up Limit Texas Hold’em cho học tăng cường.", s_cap))

    story.append(Paragraph("2.2. DQN, Double DQN với lọc hành động hợp lệ và Self-Play", s_h2))
    story.append(Paragraph(
        "Mạng Q(s, a; θ) xấp xỉ giá trị bốn hành động từ vectơ quan sát 72 chiều [2]. Mặt nạ hành động hợp lệ gán −∞ "
        "cho mọi hành động ngoài A(s) khi chọn hành động tham lam lẫn khi tính mục tiêu Bellman cho DQN chuẩn và "
        "Double DQN [3]; ở trạng thái kết thúc (d = 1), thành phần bootstrap bằng 0:",
        s_body,
    ))
    story.append(Paragraph("y<sub>DQN</sub> = r + γ · (1 − d) · max<sub>a' in A(s')</sub> Q(s', a'; θ<sup>−</sup>)", s_form))
    story.append(Paragraph("y<sub>DDQN</sub> = r + γ · (1 − d) · Q(s', argmax<sub>a' in A(s')</sub> Q(s', a'; θ); θ<sup>−</sup>)", s_form))
    story.append(Paragraph(
        "Để giảm tính phi dừng và hiện tượng quên chiến lược khi tự đấu [4], chế độ self-play lưu bản sao đóng băng "
        "định kỳ vào kho tối đa 20 phiên bản và giữ cố định đối thủ theo từng chặng 250 ván với nhiễu nhỏ ε = 0,05.",
        s_body,
    ))

    # Chapter 3
    story.append(PageBreak())
    story.append(Paragraph("Chương 3. Thiết kế hệ thống và triển khai", s_h1))
    story.append(Paragraph("3.1. Kiến trúc mã nguồn và tùy chỉnh môi trường", s_h2))
    story.append(make_table(["Tệp / Mô-đun", "Vai trò và chức năng chính"], data["arch_rows"], [4.8, 11.8], ["L", "L"]))
    story.append(Paragraph("Bảng 3.1. Cấu trúc mã nguồn hoàn chỉnh của dự án.", s_cap))
    story.append(Paragraph(
        "Lớp HeadsUpLimitHoldem khắc phục ba điểm trên RLCard 1.2.0: đặt lại history_raise_nums = [0,0,0,0] trước khi "
        "tạo quan sát đầu ván, bảo đảm big blind đi trước ở flop/turn/river theo luật heads-up, và báo lỗi ValueError "
        "ngay khi gặp hành động sai luật.",
        s_body,
    ))

    story.append(Paragraph("3.2. Bộ 5 đối thủ chưa gặp (Held-out) và cấu hình huấn luyện", s_h2))
    story.append(make_table(["Đối thủ held-out", "Đặc trưng chiến lược (chưa gặp khi huấn luyện)"], data["heldout_desc_rows"], [3.4, 13.2], ["L", "L"]))
    story.append(Paragraph("Bảng 3.2. Bộ 5 đối thủ kiểm thử chưa từng gặp (held-out) thiết kế trong tuần 4.", s_cap))
    story.append(make_table(["Thành phần", "Cấu hình áp dụng"], data["hyper_rows"], [4.8, 11.8], ["L", "L"]))
    story.append(Paragraph("Bảng 3.3. Cấu hình mạng và siêu tham số huấn luyện cho dqn_fixed và dqn_selfplay.", s_cap))

    story.append(Paragraph("3.3. Giao diện mô phỏng tương tác và kiểm thử tự động", s_h2))
    story.append(Paragraph(
        "Ứng dụng web play_ui.py chạy trên HTTP server chuẩn của Python, kết nối trực tiếp tới HeadsUpLimitHoldem, hỗ "
        "trợ chọn dqn_selfplay, dqn_fixed cùng toàn bộ tác tử đối chứng/held-out. Giao diện ẩn bài riêng của AI cho "
        "đến showdown, khóa nút hành động bất hợp lệ và chỉ mở bảng Q-values sau khi ván kết thúc (Hình 1). Toàn bộ "
        "25 kiểm thử tự động trên 3 tệp test đều đạt (Bảng 3.4).",
        s_body,
    ))
    story.append(make_fig(Path("figures/giao_dien_poker.png"), 15.6, 780 / 1240, "Hình 1. Giao diện mô phỏng web (play_ui.py) cho phép người dùng chơi trực tiếp với tác tử dqn_selfplay."))
    story.append(make_table(["Tệp kiểm thử", "Số ca", "Nội dung xác minh chính"], data["test_rows"], [3.3, 1.4, 11.9], ["L", "C", "L"], bold_last_row=True))
    story.append(Paragraph("Bảng 3.4. Tổng hợp hệ thống 25 kiểm thử tự động trên toàn bộ dự án.", s_cap))

    # Chapter 4
    story.append(PageBreak())
    story.append(Paragraph("Chương 4. Thiết lập thực nghiệm và kết quả", s_h1))
    story.append(Paragraph("4.1. Giao thức đánh giá và phân tách tập seed", s_h2))
    story.append(Paragraph(
        "Tất cả phép đo dùng chia bài đối xứng đổi ghế (paired deals), 1.000 lượt chia bài × 2 ghế × 3 seed = 6.000 "
        "ván/cặp, quy đổi cố định 1 BB = 2 chip. Bảng 4.1 cho thấy sự phân tách chặt chẽ giữa các tập seed.",
        s_body,
    ))
    story.append(make_table(["Giai đoạn", "Seed sử dụng", "Quy mô", "Mục đích"], data["seed_rows"], [3.6, 2.7, 3.3, 7.0], ["L", "C", "C", "L"]))
    story.append(Paragraph("Bảng 4.1. Phân tách tập hạt giống (seed) qua toàn bộ các giai đoạn thực nghiệm.", s_cap))

    story.append(Paragraph("4.2. Kết quả đối chứng cơ sở (Tuần 1) và điều chỉnh tham số (Tuần 2 – 3)", s_h2))
    story.append(make_table(["Tác tử", "Đối thủ", "Số ván", "BB/100", "Độ lệch chuẩn", "Tỷ lệ thắng"], data["w1_rows"], [2.6, 2.6, 2.0, 2.6, 3.0, 3.8], ["L", "L", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.2. Kết quả đánh giá đối chứng tuần 1 trên tập seed [11, 29, 47] (18.000 ván).", s_cap))
    story.append(make_table(["Cấu hình", "Kho mẫu", "Chu kỳ", "lr", "Mục tiêu Q", "TB BB/100", "Min BB/100", "vs raise_first"], data["tuning_rows"], [4.1, 1.5, 1.5, 1.2, 2.0, 2.1, 2.1, 2.1], ["L", "C", "C", "C", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.3. Kết quả khảo sát 7 cấu hình tham số self-play (50.000 ván/cấu hình, thẩm định trên seeds [101, 203]).", s_cap))
    story.append(make_fig(Path("figures/duong_hoc_tuan_2.png"), 15.6, 3.6 / 9.2, "Hình 2. Đường học trên tập seed thẩm định [101, 203] qua 100.000 ván của dqn_fixed và dqn_selfplay."))

    story.append(Paragraph("4.3. Kết quả đánh giá trên nhóm cơ sở (Tuần 2) và 5 đối thủ chưa gặp (Tuần 4)", s_h2))
    story.append(make_table(["Tác tử", "Đối thủ", "Số ván", "BB/100", "Độ lệch chuẩn", "Tỷ lệ thắng", "Tỷ lệ hành động (%)"], data["w2_rows"], [2.2, 2.1, 1.3, 1.8, 1.8, 1.8, 5.6], ["L", "L", "C", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.4. Kết quả đánh giá hai mô hình DQN trước 3 đối thủ cơ sở và đối đầu trực tiếp (seeds [11, 29, 47]).", s_cap))
    story.append(make_fig(Path("figures/so_sanh_mo_hinh_tuan_2.png"), 15.6, 3.6 / 9.2, "Hình 3. So sánh hiệu quả BB/100 của dqn_fixed và dqn_selfplay trên nhóm đối thủ cơ sở và đối đầu trực tiếp."))

    story.append(make_table(
        ["Đối thủ held-out", "dqn_fixed\nBB/100 ± SD", "dqn_fixed\nThắng", "dqn_fixed\nFree-Fold", "dqn_selfplay\nBB/100 ± SD", "dqn_selfplay\nThắng", "dqn_selfplay\nFree-Fold"],
        data["w4_main_rows"],
        [3.1, 2.7, 1.9, 1.8, 2.7, 2.0, 2.4],
        ["L", "C", "C", "C", "C", "C", "C"],
        bold_last_row=True,
    ))
    story.append(Paragraph("Bảng 4.5. So sánh khả năng tổng quát hóa giữa dqn_fixed và dqn_selfplay trên 5 đối thủ held-out (seeds [307, 409, 521]).", s_cap))

    story.append(make_table(["Tác tử", "TP", "TAG", "Mixed", "LP", "LAG", "TB BB/100", "Min BB/100"], data["w4_baseline_rows"], [2.4, 1.9, 1.9, 1.9, 1.9, 1.9, 2.3, 2.4], ["L", "C", "C", "C", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.6. So sánh tổng hợp BB/100 của 3 baseline và 2 mô hình DQN trên 5 đối thủ chưa gặp.", s_cap))
    story.append(make_fig(Path("figures/ket_qua_heldout_tuan_4.png"), 15.6, 3.85 / 9.6, "Hình 4. Hiệu quả BB/100 trên 5 đối thủ chưa gặp và chỉ số tổng hợp trên tập seed giữ riêng [307, 409, 521]."))

    story.append(make_table(["Mô hình", "Raise (%)", "Call (%)", "Check (%)", "Fold (%)", "Free-Fold (%)"], data["w4_action_rows"], [3.1, 2.5, 2.5, 2.5, 2.5, 3.5], ["L", "C", "C", "C", "C", "C"]))
    story.append(Paragraph("Bảng 4.7. Phân bố hành động trung bình và tỷ lệ bỏ bài khi check miễn phí (Free-Fold) trước 5 đối thủ held-out.", s_cap))
    story.append(make_fig(Path("figures/phan_bo_hanh_dong_tuan_4.png"), 15.6, 3.6 / 9.6, "Hình 5. Phân bố hành động trung bình và tỷ lệ bỏ bài bất hợp lý (Free-Fold) theo từng đối thủ held-out."))

    story.append(Paragraph("4.4. Trả lời câu hỏi nghiên cứu", s_h2))
    story.append(Paragraph(
        f"Trong ngân sách 100.000 ván với MLP-DQN trên quan sát 72 chiều, self-play không vượt trội về điểm trung bình "
        f"5 đối thủ held-out ({fmt_num(sp4_sum['avg_bb_per_100'], 2, signed=True)} so với {fmt_num(fx4_sum['avg_bb_per_100'], 2, signed=True)} BB/100) "
        f"do dqn_fixed chơi cược dày (raise 67,3 %) khai thác tốt các đối thủ chặt và do dqn_selfplay bị thất thoát EV "
        f"từ tỷ lệ free-fold 8,95 %. Tuy nhiên, dqn_selfplay cải thiện độ chống chịu trước các đối thủ khó/hung hăng "
        f"(thua ít hơn ở cả loose_passive lẫn loose_aggressive với phương sai thấp hơn gần 5 lần, đồng thời áp đảo "
        f"raise_first +56,51 BB/100 ở tuần 2). Hai mô hình đối đầu trực tiếp ngang sức trên cả hai tập seed kiểm thử.",
        s_body,
    ))

    # Chapter 5 & 6
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("Chương 5. Thảo luận, hạn chế và hướng phát triển", s_h1))
    story.append(bul("Biểu diễn 72 chiều", "RLCard gộp chung bài riêng và bài chung vào 52 bit đầu và thiếu thông tin kích thước pot/vị trí, hạn chế khả năng định giá bài tinh tế của mạng MLP trong 100.000 ván."))
    story.append(bul("Lỗi Free-Fold", "RLCard cho phép fold khi check miễn phí; lọc bỏ hành động bị chi phối chặt này là cải tiến tức thời có thể khôi phục 10–15 BB/100 cho self-play."))
    story.append(bul("Chiến lược thuần vs cân bằng Nash", "DQN tham lam không biểu diễn được chiến lược hỗn hợp tối ưu của Poker. Hướng phát triển trọng tâm là nâng cấp lên NFSP [4] hoặc Deep CFR kết hợp mở rộng ngân sách huấn luyện trên GPU."))

    story.append(Paragraph("Chương 6. Kết luận", s_h1))
    story.append(Paragraph(
        "Dự án đã hoàn tất trọn vẹn 4 tuần thực hiện: xây dựng môi trường Heads-up Limit Texas Hold’em chuẩn hóa, "
        "triển khai và so sánh hai chế độ huấn luyện DQN (fixed và self-play), kiểm chứng tổng quát hóa trên 5 đối "
        "thủ chưa gặp với quy mô 216.000 ván đánh giá đối xứng, hoàn thiện giao diện web tương tác và 25 kiểm thử tự "
        "động đều đạt. Kết quả thực nghiệm làm rõ sự đánh đổi giữa khả năng khai thác nhóm đối thủ chặt của dqn_fixed "
        "và độ chống chịu trước đối thủ hung hăng của dqn_selfplay, đồng thời chỉ ra các hướng nâng cấp khả thi.",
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

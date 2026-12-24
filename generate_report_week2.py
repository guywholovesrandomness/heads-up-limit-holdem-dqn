import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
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
BORDER_HEX = "CAD4DC"
LINK_HEX = "215483"

NAVY_RGB = RGBColor(0x17, 0x2B, 0x42)
MUTED_RGB = RGBColor(0x51, 0x61, 0x71)
LINK_RGB = RGBColor(0x21, 0x54, 0x83)

RL_NAVY = colors.HexColor("#172B42")
RL_MUTED = colors.HexColor("#516171")
RL_HEADER_BG = colors.HexColor("#EDF2F6")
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
    if abs(lr - 5e-4) < 1e-9:
        return "5e-4"
    return f"{lr:.0e}"


def load_report_data():
    tuning = json.loads(Path("logs/ket_qua_thu_nghiem_tham_so.json").read_text(encoding="utf-8"))
    eval_data = json.loads(Path("ket_qua_tuan_2.json").read_text(encoding="utf-8"))
    fixed_log = json.loads(Path("logs/train_fixed.json").read_text(encoding="utf-8"))
    sp_log = json.loads(Path("logs/train_selfplay.json").read_text(encoding="utf-8"))
    return tuning, eval_data, fixed_log, sp_log


def build_sections(tuning, eval_data, fixed_log, sp_log):
    fx_map = {m["opponent"]: m for m in eval_data["dqn_fixed_vs_baselines"]}
    sp_map = {m["opponent"]: m for m in eval_data["dqn_selfplay_vs_baselines"]}
    h2h = eval_data["head_to_head"]

    fx_avg = sum(fx_map[o]["bb_per_100_mean"] for o in ("random", "check_call", "raise_first")) / 3.0
    sp_avg = sum(sp_map[o]["bb_per_100_mean"] for o in ("random", "check_call", "raise_first")) / 3.0

    fx_final_val = fixed_log["history"][-1]["val"]["avg_bb_per_100"]
    sp_final_val = sp_log["history"][-1]["val"]["avg_bb_per_100"]
    sp_final_rf_val = sp_log["history"][-1]["val"]["by_opponent_bb_per_100"]["raise_first"]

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

    eval_rows = []
    for m in eval_data["dqn_fixed_vs_baselines"] + eval_data["dqn_selfplay_vs_baselines"] + [h2h]:
        ar = m["action_rates"]
        action_str = (
            f"R {ar['raise']*100:.1f} / C {ar['call']*100:.1f} / "
            f"Ch {ar['check']*100:.1f} / F {ar['fold']*100:.1f}"
        ).replace(".", ",")
        eval_rows.append([
            m["agent"],
            m["opponent"],
            fmt_int(m["hands"]),
            fmt_num(m["bb_per_100_mean"], 2, signed=True),
            fmt_num(m["bb_per_100_sample_sd"], 2, signed=False),
            fmt_pct(m["win_rate_mean"], 2),
            action_str,
        ])

    hyper_rows = [
        ["Kiến trúc mạng Q", "MLP 72 → 256 → 256 → 4 (ReLU)"],
        ["Ngân sách huấn luyện", "100.000 ván/mô hình (seed 1001, đổi ghế luân phiên 50/50)"],
        ["Hệ số chiết khấu / Batch / Buffer", "γ = 0,99; batch = 128; ReplayBuffer = 100.000 mẫu"],
        ["Lịch khám phá ε-greedy", "Giảm tuyến tính từ 1,00 xuống 0,05 trong 150.000 bước"],
        ["Tối ưu hóa & mạng mục tiêu", "Adam (lr = 1e-4), Smooth L1 Loss, clip = 10,0; đồng bộ mỗi 2.000 bước cập nhật"],
        ["Chế độ dqn_fixed", "Double DQN; đối thủ mỗi ván chọn đều từ {random, check_call, raise_first}"],
        ["Chế độ dqn_selfplay", "DQN chuẩn (chọn từ thử nghiệm tham số); pool mixed (50 % mới nhất + 50 % cũ), lưu mỗi 5.000 ván (20 snapshot), giữ cố định đối thủ 250 ván/chặng, ε đối thủ = 0,05"],
    ]

    refs = [
        (
            "[1] Zha, D. và cộng sự (2020). RLCard: A Platform for Reinforcement Learning in Card Games. IJCAI, tr. 5264–5266. ",
            "https://doi.org/10.24963/ijcai.2020/764",
        ),
        (
            "[2] Mnih, V. và cộng sự (2015). Human-level control through deep reinforcement learning. Nature, 518, tr. 529–533. ",
            "https://doi.org/10.1038/nature14236",
        ),
        (
            "[3] van Hasselt, H., Guez, A., và Silver, D. (2016). Deep Reinforcement Learning with Double Q-learning. AAAI, tr. 2094–2100. ",
            "https://doi.org/10.1609/aaai.v30i1.10295",
        ),
        (
            "[4] Heinrich, J., và Silver, D. (2016). Deep Reinforcement Learning from Self-Play in Imperfect-Information Games. arXiv:1603.01121. ",
            "https://arxiv.org/abs/1603.01121",
        ),
        (
            "[5] RLCard. Games in RLCard, mục Limit Texas Hold’em. ",
            "https://rlcard.org/games.html#limit-texas-hold-em",
        ),
    ]

    return {
        "fx_map": fx_map,
        "sp_map": sp_map,
        "h2h": h2h,
        "fx_avg": fx_avg,
        "sp_avg": sp_avg,
        "fx_final_val": fx_final_val,
        "sp_final_val": sp_final_val,
        "sp_final_rf_val": sp_final_rf_val,
        "tuning_rows": tuning_rows,
        "eval_rows": eval_rows,
        "hyper_rows": hyper_rows,
        "refs": refs,
    }


# ---------------- DOCX HELPERS ----------------

def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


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
    sz.set(qn("w:val"), "21")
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
    # Thin top border on footer paragraph matching Week 1 visual divider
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


def style_run(run, size_pt=12, bold=False, italic=False, color=NAVY_RGB):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def add_heading(doc, text, page_break=False):
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.space_before = Pt(12 if not page_break else 0)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size_pt=13.5, bold=True, color=NAVY_RGB)
    return p


def add_body(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.22
    r = p.add_run(text)
    style_run(r, size_pt=11.5, color=NAVY_RGB)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    style_run(r, size_pt=10, italic=True, color=MUTED_RGB)
    return p


def add_styled_table(doc, headers, rows, col_widths_cm, alignments, font_size_pt=9.5):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    for c_idx, header in enumerate(headers):
        cell = table.rows[0].cells[c_idx]
        cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, HEADER_BG_HEX)
        p = cell.paragraphs[0]
        p.alignment = alignments[c_idx]
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(header)
        style_run(r, size_pt=font_size_pt, bold=True, color=NAVY_RGB)

    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx + 1]
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = alignments[c_idx]
            p.paragraph_format.space_before = Pt(3.5)
            p.paragraph_format.space_after = Pt(3.5)
            r = p.add_run(str(val))
            style_run(r, size_pt=font_size_pt, bold=False, color=NAVY_RGB)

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
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)
    add_page_number_footer(section)

    # ---- Cover Page (matching Week 1 exact layout) ----
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(22)
    p.paragraph_format.space_after = Pt(3)
    style_run(p.add_run("ĐẠI HỌC BÁCH KHOA HÀ NỘI"), size_pt=13, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    style_run(p.add_run("TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG"), size_pt=13, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(115)
    p.paragraph_format.space_after = Pt(7)
    style_run(p.add_run("BÁO CÁO TIẾN ĐỘ PROJECT 1"), size_pt=25, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(35)
    style_run(p.add_run("TUẦN 2"), size_pt=14, bold=True, color=MUTED_RGB)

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
    ]):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(3.6)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(7.9))
        p.paragraph_format.space_before = Pt(54 if idx == 0 else 0)
        p.paragraph_format.space_after = Pt(7)
        style_run(p.add_run(f"{label}\t{val}"), size_pt=13, bold=False)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(117)
    p.paragraph_format.space_after = Pt(0)
    style_run(p.add_run("Hà Nội, tháng 12 năm 2026"), size_pt=12, italic=True, color=MUTED_RGB)

    # ---- Section 1 ----
    add_heading(doc, "1. Mục tiêu tuần 2", page_break=True)
    add_body(
        doc,
        "Trong giai đoạn này, đề tài triển khai hoàn chỉnh tác tử Deep Q-Network (DQN) bằng PyTorch trên môi trường "
        "Heads-up Limit Texas Hold’em đã kiểm thử từ tuần 1 và xây dựng hai mô hình cùng ngân sách số ván để so sánh: "
        "(i) mô hình DQN cơ sở huấn luyện với các đối thủ cố định (dqn_fixed) và (ii) mô hình DQN huấn luyện bằng "
        "phương pháp tự đấu (self-play) với các phiên bản đã lưu của chính mô hình (dqn_selfplay). Quá trình thực hiện "
        "bao gồm cả lưu trữ mô hình, dữ liệu huấn luyện, thử nghiệm điều chỉnh tham số self-play và đánh giá đối chứng "
        "bằng cùng chỉ số BB/100."
    )

    # ---- Section 2 ----
    add_heading(doc, "2. Triển khai DQN có lọc hành động hợp lệ")
    add_body(
        doc,
        "Tác tử DQN được triển khai trong tệp dqn_agent.py bằng PyTorch 2.15.0 (CPU), sử dụng duy nhất vectơ quan sát "
        "72 phần tử của RLCard 1.2.0 (52 bit đánh dấu các lá bài riêng và bài chung đã quan sát, cùng 20 bit mã hóa số "
        "lần tăng cược ở bốn vòng) và tập hành động hợp lệ do môi trường cung cấp. Mạng Q gồm hai tầng ẩn đầy đủ kích "
        "thước 256 nút với hàm kích hoạt ReLU (72 → 256 → 256 → 4), xuất bốn giá trị hành động tương ứng với call, "
        "raise, fold và check. Tác tử không truy cập bài riêng của đối thủ hay trạng thái thông tin đầy đủ."
    )
    add_body(
        doc,
        "Cơ chế lọc hành động hợp lệ (legal-action masking) được áp dụng đồng nhất ở cả hai khâu. Khi chọn hành động, "
        "nhánh khám phá ngẫu nhiên của ε-greedy chỉ rút đều từ tập legal_actions, còn nhánh tham lam (và toàn bộ quá "
        "trình đánh giá eval_step) gán giá trị −∞ cho mọi hành động không hợp lệ trước khi lấy argmax. Khi tính mục "
        "tiêu TD trong bộ nhớ trải nghiệm ReplayBuffer (dung lượng 100.000 mẫu), mỗi mẫu lưu thêm mặt nạ hành động hợp "
        "lệ của trạng thái kế tiếp (next_legal_mask). Mục tiêu Bellman chỉ xét giá trị Q trong các hành động hợp lệ "
        "của trạng thái kế tiếp cho cả biến thể DQN chuẩn [2] và Double DQN [3]; với mẫu kết thúc ván, thành phần "
        "bootstrap được gán bằng 0 để tránh sai số số học."
    )
    add_body(
        doc,
        "Trong vòng lặp huấn luyện (train.py), mẫu chuyển trạng thái được ghi nhận riêng theo từng lượt quyết định của "
        "tác tử học: các bước trung gian nhận phần thưởng 0, còn bước quyết định cuối ván nhận phần thưởng ròng cuối "
        "ván theo đơn vị big blind (1 BB = 2 chip). Hàm mất mát là Smooth L1 (Huber) kết hợp cắt chuẩn gradient ở "
        "ngưỡng 10,0 và đồng bộ mạng mục tiêu định kỳ. Bộ kiểm thử tự động được mở rộng thêm 8 ca kiểm thử mới trong "
        "test_dqn.py (lọc hành động hợp lệ khi suy luận và khi tính mục tiêu Q, bộ nhớ vòng, lưu/nạp mô hình, chỉ dùng "
        "thông tin quan sát được, chạy thử hai chế độ huấn luyện và độ lặp lại đánh giá). Toàn bộ 17 kiểm thử tự động "
        "cùng bộ tuần 1 đều đạt."
    )

    add_styled_table(
        doc,
        ["Thành phần", "Cấu hình áp dụng"],
        data["hyper_rows"],
        [5.0, 11.4],
        [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=9.5,
    )

    # ---- Section 3 ----
    add_heading(doc, "3. Huấn luyện DQN với đối thủ cố định")
    add_body(
        doc,
        "Mô hình dqn_fixed được huấn luyện với ngân sách 100.000 ván (seed 1001), đổi ghế 0 và 1 luân phiên sau mỗi "
        "ván để cân bằng vị trí small blind và big blind. Ở mỗi ván, đối thủ được chọn đều từ ba tác tử cố định đã xây "
        "dựng ở tuần 1 (random, check_call, raise_first), giúp bộ nhớ trải nghiệm luôn chứa phân bố ổn định trước cả "
        "lối chơi ngẫu nhiên, thụ động và chủ động tăng cược."
    )
    add_body(
        doc,
        "Để tách biệt hoàn toàn với tập kiểm thử [11, 29, 47], quá trình theo dõi đường học và chọn siêu tham số dùng "
        "tập seed thẩm định riêng [101, 203] (500 lượt chia bài mỗi ghế cho mỗi seed, tương đương 2.000 ván/đối thủ "
        "tại mỗi mốc 10.000 ván). Thử nghiệm ban đầu cho thấy tốc độ học 5e-4 khiến giá trị Q dao động mạnh do phương "
        "sai lớn của kết quả so bài trong Limit Hold’em; khi giảm tốc độ học xuống 1e-4 và tăng chu kỳ đồng bộ mạng "
        "mục tiêu lên 2.000 bước cập nhật, mô hình hội tụ ổn định hơn. Tại mốc 100.000 ván, dqn_fixed đạt trung bình "
        f"thẩm định {fmt_num(data['fx_final_val'], 2, signed=True)} BB/100 (thắng cả ba đối thủ cố định). Mô hình và "
        "nhật ký huấn luyện được lưu tại models/dqn_fixed.pt và logs/train_fixed.json."
    )

    # ---- Section 4 ----
    add_heading(doc, "4. Huấn luyện tự đấu và thử nghiệm điều chỉnh tham số")
    add_body(
        doc,
        "Chế độ self-play (dqn_selfplay) bắt đầu từ mạng khởi tạo mới và không sử dụng các đối thủ đối chứng trong "
        "suốt quá trình huấn luyện. Trong chặng khởi động đầu tiên (trước mốc lưu phiên bản đầu tiên), cả hai ghế hành "
        "động theo chính sách ε-greedy của mạng hiện tại nhưng chỉ thu thập dữ liệu từ một ghế để giữ đúng ngân sách "
        "100.000 ván như dqn_fixed. Sau mỗi chu kỳ snapshot_interval ván, một bản sao đóng băng của mạng được thêm vào "
        "kho đối thủ (tối đa 20 phiên bản) và lưu ra đĩa trong thư mục models/selfplay_snapshots/. Trong mỗi chặng "
        "250 ván, đối thủ tự đấu được giữ cố định và áp dụng mức nhiễu nhỏ ε = 0,05 nhằm giảm biến động và tránh điểm "
        "mù chiến lược [4]."
    )
    add_body(
        doc,
        "Để điều chỉnh tham số self-play, 7 cấu hình ứng viên được chạy thử trong tune_selfplay.py (50.000 ván mỗi "
        "cấu hình, seed 2001) và đánh giá hoàn toàn trên tập seed thẩm định [101, 203]. Các yếu tố khảo sát gồm chiến "
        "lược lấy mẫu kho phiên bản (mixed: 50 % bản mới nhất + 50 % ngẫu nhiên các bản cũ; uniform: chọn đều; latest: "
        "chỉ đấu bản mới nhất), chu kỳ lưu phiên bản (2.000, 5.000, 10.000 ván), tốc độ học (1e-4 và 2e-4) và loại "
        "mục tiêu Q (Double DQN so với DQN chuẩn). Dữ liệu đầy đủ được lưu trong logs/ket_qua_thu_nghiem_tham_so.json."
    )

    add_styled_table(
        doc,
        ["Cấu hình", "Kho mẫu", "Chu kỳ", "lr", "Mục tiêu Q", "TB BB/100", "Min BB/100", "vs raise_first"],
        data["tuning_rows"],
        [4.1, 1.5, 1.5, 1.1, 2.0, 2.0, 2.1, 2.1],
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
        font_size_pt=8.5,
    )

    add_body(
        doc,
        "Kết quả thử nghiệm trên tập thẩm định cho thấy ba xu hướng rõ ràng. Thứ nhất, chiến lược lấy mẫu mixed vượt "
        "trội so với latest và uniform: giữ lại các phiên bản cũ trong kho đối thủ giúp giảm mạnh mức thua ở đối thủ "
        "xấu nhất (từ −60,60 xuống −27,15 BB/100 khi dùng Double DQN). Thứ hai, chu kỳ lưu 5.000 ván cân bằng tốt hơn "
        "giữa tốc độ cập nhật đối thủ và độ ổn định so với 2.000 hoặc 10.000 ván. Thứ ba, trong bối cảnh tự đấu, DQN "
        "chuẩn có lọc hành động hợp lệ (sp_mixed_5k_std_lr1e4) vượt rõ rệt Double DQN ở cả trung bình (+71,80 so với "
        "+36,87 BB/100) lẫn trường hợp xấu nhất (−20,45 so với −27,15 BB/100), do Double DQN có xu hướng ước lượng "
        "thấp và làm tác tử trở nên quá thận trọng khi tự đấu."
    )
    add_body(
        doc,
        "Từ kết quả này, cấu hình sp_mixed_5k_std_lr1e4 được chọn để huấn luyện mô hình self-play chính thức đủ "
        "100.000 ván (seed 1001, cùng ngân sách với dqn_fixed), tạo ra 20 phiên bản snapshot đã lưu và mô hình cuối "
        "models/dqn_selfplay.pt (nhật ký tại logs/train_selfplay.json). Trên tập thẩm định, dù chưa từng gặp "
        f"raise_first khi huấn luyện, hiệu quả của dqn_selfplay trước đối thủ này tăng đều qua các giai đoạn và đạt "
        f"{fmt_num(data['sp_final_rf_val'], 1, signed=True)} BB/100 ở mốc 100.000 ván (trung bình ba đối thủ "
        f"{fmt_num(data['sp_final_val'], 2, signed=True)} BB/100)."
    )

    p_img1 = doc.add_paragraph()
    p_img1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img1.paragraph_format.space_before = Pt(4)
    p_img1.paragraph_format.space_after = Pt(2)
    p_img1.add_run().add_picture("figures/duong_hoc_tuan_2.png", width=Cm(16.0))
    add_caption(
        doc,
        "Hình 1. Đường học trên tập seed thẩm định [101, 203] qua 100.000 ván huấn luyện của dqn_fixed và dqn_selfplay."
    )

    # ---- Section 5 ----
    add_heading(doc, "5. Đánh giá và so sánh hai mô hình")
    add_body(
        doc,
        "Hai mô hình chính thức (models/dqn_fixed.pt và models/dqn_selfplay.pt) được đánh giá bằng evaluate_models.py "
        "trên cùng tập seed kiểm thử của tuần 1 là [11, 29, 47] (độc lập với quá trình huấn luyện và điều chỉnh tham "
        "số). Mỗi cặp đấu chạy 1.000 lượt chia bài lặp hai lần đổi vị trí ghế cho mỗi seed, tương đương 6.000 ván/cặp "
        "và tổng cộng 42.000 ván cho 7 cặp đấu (gồm 6 cặp với đối thủ cơ sở và 1 cặp đối đầu trực tiếp). Đơn vị quy "
        "đổi giữ nguyên 1 BB = 2 chip; BB/100 bằng 100 lần trung bình số BB ròng mỗi ván. Hai lần chạy kiểm thử độc "
        "lập cho kết quả trùng khớp hoàn toàn; dữ liệu chi tiết theo từng seed được lưu trong ket_qua_tuan_2.json. "
        "Cột cuối ghi tỷ lệ chọn bốn hành động của tác tử ở cột đầu (R: raise, C: call, Ch: check, F: fold)."
    )

    add_styled_table(
        doc,
        ["Tác tử", "Đối thủ", "Số ván", "BB/100", "Độ lệch chuẩn", "Tỷ lệ thắng", "Tỷ lệ hành động (%)"],
        data["eval_rows"],
        [2.2, 2.1, 1.3, 1.8, 1.8, 1.7, 5.5],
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

    p_img2 = doc.add_paragraph()
    p_img2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img2.paragraph_format.space_before = Pt(2)
    p_img2.paragraph_format.space_after = Pt(2)
    p_img2.add_run().add_picture("figures/so_sanh_mo_hinh_tuan_2.png", width=Cm(16.0))
    add_caption(
        doc,
        "Hình 2. So sánh BB/100 (trung bình ± độ lệch chuẩn mẫu qua 3 seed) trên tập kiểm thử [11, 29, 47]."
    )

    fx = data["fx_map"]
    sp = data["sp_map"]
    h2h = data["h2h"]
    add_body(
        doc,
        f"Kết quả kiểm thử phản ánh sự khác biệt rõ rệt về chiến lược giữa hai chế độ huấn luyện. Mô hình dqn_fixed "
        f"đạt lợi nhuận dương trước cả ba đối thủ đã xuất hiện khi huấn luyện: {fmt_num(fx['random']['bb_per_100_mean'], 2, signed=True)} "
        f"BB/100 trước random, {fmt_num(fx['check_call']['bb_per_100_mean'], 2, signed=True)} BB/100 trước check_call và "
        f"{fmt_num(fx['raise_first']['bb_per_100_mean'], 2, signed=True)} BB/100 trước raise_first (trung bình "
        f"{fmt_num(data['fx_avg'], 2, signed=True)} BB/100). Tuy nhiên, dqn_fixed chơi theo xu hướng cược dày "
        "(tỷ lệ raise 63,3–72,1 %, tỷ lệ fold chỉ 0,7–1,8 %) để khai thác đặc thù của nhóm đối thủ cố định."
    )
    add_body(
        doc,
        f"Ngược lại, dù hoàn toàn chưa gặp các tác tử đối chứng trong quá trình huấn luyện, dqn_selfplay vẫn đạt "
        f"{fmt_num(sp['random']['bb_per_100_mean'], 2, signed=True)} BB/100 trước random và nổi bật nhất là đạt "
        f"{fmt_num(sp['raise_first']['bb_per_100_mean'], 2, signed=True)} ± {fmt_num(sp['raise_first']['bb_per_100_sample_sd'], 2)} "
        f"BB/100 trước raise_first — cao hơn dqn_fixed hơn 54 BB/100. Khi đối đầu trực tiếp trong 6.000 ván, hai mô "
        f"hình đạt kết quả gần như cân bằng ({fmt_num(h2h['bb_per_100_mean'], 2, signed=True)} ± "
        f"{fmt_num(h2h['bb_per_100_sample_sd'], 2)} BB/100 nghiêng nhẹ về dqn_selfplay). Hạn chế chính quan sát thấy "
        f"là dqn_selfplay thua nhẹ trước check_call ({fmt_num(sp['check_call']['bb_per_100_mean'], 2, signed=True)} "
        "BB/100) do vẫn bỏ bài ở 7,1 % lượt quyết định (RLCard cho phép hành động fold ngay cả khi check miễn phí) và "
        "chưa tăng cược đủ mạnh để khai thác đối thủ hoàn toàn không bao giờ bỏ bài. Ngoài ra, biểu diễn 72 phần tử "
        "của RLCard gộp chung bài riêng và bài chung nên mạng MLP có giới hạn nhất định trong ngân sách 100.000 ván."
    )

    # ---- Section 6 ----
    add_heading(doc, "6. Kế hoạch giai đoạn tiếp theo")
    add_body(
        doc,
        "Giai đoạn tiếp theo tập trung trả lời đầy đủ câu hỏi nghiên cứu và hoàn thiện sản phẩm: (i) thiết kế nhóm đối "
        "thủ kiểm thử chưa từng gặp (held-out) với các phong cách đa dạng hơn (ví dụ chặt-thụ động, rộng-hung hăng và "
        "tác tử theo sức mạnh bài) trên tập seed đánh giá giữ riêng để so sánh khả năng tổng quát hóa giữa dqn_fixed "
        "và dqn_selfplay; (ii) xây dựng giao diện mô phỏng trực quan cho phép người dùng chơi trực tiếp Heads-up Limit "
        "Texas Hold’em với tác tử AI; (iii) tổng hợp toàn bộ kết quả thực nghiệm, phân tích hạn chế và hoàn thiện mã "
        "nguồn cùng báo cáo tổng kết."
    )

    # ---- References ----
    add_heading(doc, "Tài liệu tham khảo")
    for text, url in data["refs"]:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(text)
        style_run(r, size_pt=10.5, color=NAVY_RGB)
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
    y_line = 1.65 * cm
    canvas.setStrokeColor(RL_BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(doc.leftMargin, y_line, width - doc.rightMargin, y_line)
    canvas.setFont("LibSerif", 10)
    canvas.setFillColor(RL_MUTED)
    canvas.drawRightString(width - doc.rightMargin, 1.15 * cm, str(doc.page))
    canvas.restoreState()


def on_first_page(canvas, doc):
    pass


def generate_pdf(data, out_path):
    register_fonts()
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2.3 * cm,
        rightMargin=2.3 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.1 * cm,
        title="Báo cáo tiến độ Project 1 - Tuần 2",
        author="Tạ Đình Quốc",
    )

    s_uni = ParagraphStyle("uni", fontName="LibSerif-Bold", fontSize=13, leading=17, alignment=TA_CENTER, textColor=RL_NAVY)
    s_title = ParagraphStyle("title", fontName="LibSerif-Bold", fontSize=24, leading=30, alignment=TA_CENTER, textColor=RL_NAVY)
    s_week = ParagraphStyle("week", fontName="LibSerif-Bold", fontSize=14, leading=18, alignment=TA_CENTER, textColor=RL_MUTED)
    s_topic = ParagraphStyle("topic", fontName="LibSerif-Bold", fontSize=16.5, leading=22, alignment=TA_CENTER, textColor=RL_NAVY)
    s_meta = ParagraphStyle("meta", fontName="LibSerif", fontSize=12.5, leading=18, alignment=TA_LEFT, textColor=RL_NAVY)
    s_date = ParagraphStyle("date", fontName="LibSerif-Italic", fontSize=12, leading=16, alignment=TA_CENTER, textColor=RL_MUTED)

    s_h1 = ParagraphStyle("h1", fontName="LibSerif-Bold", fontSize=13.5, leading=18, spaceBefore=10, spaceAfter=5, textColor=RL_NAVY, keepWithNext=True)
    s_body = ParagraphStyle("body", fontName="LibSerif", fontSize=11, leading=15.0, alignment=TA_JUSTIFY, spaceAfter=5.5, textColor=RL_NAVY)
    s_cap = ParagraphStyle("cap", fontName="LibSerif-Italic", fontSize=9.5, leading=13, alignment=TA_CENTER, spaceBefore=2, spaceAfter=8, textColor=RL_MUTED)
    s_ref = ParagraphStyle("ref", fontName="LibSerif", fontSize=10, leading=14, alignment=TA_LEFT, spaceAfter=4, textColor=RL_NAVY)

    s_th = ParagraphStyle("th", fontName="LibSerif-Bold", fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=RL_NAVY)
    s_th_l = ParagraphStyle("thl", fontName="LibSerif-Bold", fontSize=8.5, leading=11, alignment=TA_LEFT, textColor=RL_NAVY)
    s_td = ParagraphStyle("td", fontName="LibSerif", fontSize=8.3, leading=10.8, alignment=TA_CENTER, textColor=RL_NAVY)
    s_td_l = ParagraphStyle("tdl", fontName="LibSerif", fontSize=8.3, leading=10.8, alignment=TA_LEFT, textColor=RL_NAVY)
    s_td_cfg_l = ParagraphStyle("tdcfgl", fontName="LibSerif", fontSize=9.2, leading=12.2, alignment=TA_LEFT, textColor=RL_NAVY)
    s_th_cfg_l = ParagraphStyle("thcfgl", fontName="LibSerif-Bold", fontSize=9.5, leading=12.5, alignment=TA_LEFT, textColor=RL_NAVY)

    story = []

    # ---- Cover page ----
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph("ĐẠI HỌC BÁCH KHOA HÀ NỘI", s_uni))
    story.append(Spacer(1, 0.12 * cm))
    story.append(Paragraph("TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG", s_uni))
    story.append(Spacer(1, 4.2 * cm))
    story.append(Paragraph("BÁO CÁO TIẾN ĐỘ PROJECT 1", s_title))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("TUẦN 2", s_week))
    story.append(Spacer(1, 1.3 * cm))
    story.append(Paragraph("ỨNG DỤNG HỌC TĂNG CƯỜNG<br/>TRONG XÂY DỰNG AGENT CHƠI POKER", s_topic))
    story.append(Spacer(1, 2.2 * cm))

    meta_tbl = Table(
        [
            [Paragraph("Giảng viên hướng dẫn", s_meta), Paragraph("Ths. Vũ Đức Vượng", s_meta)],
            [Paragraph("Sinh viên thực hiện", s_meta), Paragraph("Tạ Đình Quốc", s_meta)],
        ],
        colWidths=[4.7 * cm, 5.2 * cm],
    )
    meta_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 5.0 * cm))
    story.append(Paragraph("Hà Nội, tháng 12 năm 2026", s_date))
    story.append(PageBreak())

    def make_table(headers, rows, col_widths, left_cols, cfg_style=False):
        th_l = s_th_cfg_l if cfg_style else s_th_l
        td_l = s_td_cfg_l if cfg_style else s_td_l
        data_cells = [
            [Paragraph(h, th_l if i in left_cols else s_th) for i, h in enumerate(headers)]
        ]
        for row in rows:
            data_cells.append([
                Paragraph(str(val), td_l if i in left_cols else s_td) for i, val in enumerate(row)
            ])
        tbl = Table(data_cells, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), RL_HEADER_BG),
            ("LINEABOVE", (0, 0), (-1, 0), 0.7, RL_BORDER),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, RL_BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        return tbl

    # ---- Section 1 ----
    story.append(Paragraph("1. Mục tiêu tuần 2", s_h1))
    story.append(Paragraph(
        "Trong giai đoạn này, đề tài triển khai hoàn chỉnh tác tử Deep Q-Network (DQN) bằng PyTorch trên môi trường "
        "Heads-up Limit Texas Hold’em đã kiểm thử từ tuần 1 và xây dựng hai mô hình cùng ngân sách số ván để so sánh: "
        "(i) mô hình DQN cơ sở huấn luyện với các đối thủ cố định (dqn_fixed) và (ii) mô hình DQN huấn luyện bằng "
        "phương pháp tự đấu (self-play) với các phiên bản đã lưu của chính mô hình (dqn_selfplay). Quá trình thực hiện "
        "bao gồm cả lưu trữ mô hình, dữ liệu huấn luyện, thử nghiệm điều chỉnh tham số self-play và đánh giá đối chứng "
        "bằng cùng chỉ số BB/100.",
        s_body,
    ))

    # ---- Section 2 ----
    story.append(Paragraph("2. Triển khai DQN có lọc hành động hợp lệ", s_h1))
    story.append(Paragraph(
        "Tác tử DQN được triển khai trong tệp dqn_agent.py bằng PyTorch 2.15.0 (CPU), sử dụng duy nhất vectơ quan sát "
        "72 phần tử của RLCard 1.2.0 (52 bit đánh dấu các lá bài riêng và bài chung đã quan sát, cùng 20 bit mã hóa số "
        "lần tăng cược ở bốn vòng) và tập hành động hợp lệ do môi trường cung cấp. Mạng Q gồm hai tầng ẩn đầy đủ kích "
        "thước 256 nút với hàm kích hoạt ReLU (72 → 256 → 256 → 4), xuất bốn giá trị hành động tương ứng với call, "
        "raise, fold và check. Tác tử không truy cập bài riêng của đối thủ hay trạng thái thông tin đầy đủ.",
        s_body,
    ))
    story.append(Paragraph(
        "Cơ chế lọc hành động hợp lệ (legal-action masking) được áp dụng đồng nhất ở cả hai khâu. Khi chọn hành động, "
        "nhánh khám phá ngẫu nhiên của ε-greedy chỉ rút đều từ tập legal_actions, còn nhánh tham lam (và toàn bộ quá "
        "trình đánh giá eval_step) gán giá trị −∞ cho mọi hành động không hợp lệ trước khi lấy argmax. Khi tính mục "
        "tiêu TD trong bộ nhớ trải nghiệm ReplayBuffer (dung lượng 100.000 mẫu), mỗi mẫu lưu thêm mặt nạ hành động hợp "
        "lệ của trạng thái kế tiếp (next_legal_mask). Mục tiêu Bellman chỉ xét giá trị Q trong các hành động hợp lệ "
        "của trạng thái kế tiếp cho cả biến thể DQN chuẩn [2] và Double DQN [3]; với mẫu kết thúc ván, thành phần "
        "bootstrap được gán bằng 0 để tránh sai số số học.",
        s_body,
    ))
    story.append(Paragraph(
        "Trong vòng lặp huấn luyện (train.py), mẫu chuyển trạng thái được ghi nhận riêng theo từng lượt quyết định của "
        "tác tử học: các bước trung gian nhận phần thưởng 0, còn bước quyết định cuối ván nhận phần thưởng ròng cuối "
        "ván theo đơn vị big blind (1 BB = 2 chip). Hàm mất mát là Smooth L1 (Huber) kết hợp cắt chuẩn gradient ở "
        "ngưỡng 10,0 và đồng bộ mạng mục tiêu định kỳ. Bộ kiểm thử tự động được mở rộng thêm 8 ca kiểm thử mới trong "
        "test_dqn.py (lọc hành động hợp lệ khi suy luận và khi tính mục tiêu Q, bộ nhớ vòng, lưu/nạp mô hình, chỉ dùng "
        "thông tin quan sát được, chạy thử hai chế độ huấn luyện và độ lặp lại đánh giá). Toàn bộ 17 kiểm thử tự động "
        "cùng bộ tuần 1 đều đạt.",
        s_body,
    ))
    story.append(Spacer(1, 0.1 * cm))
    story.append(make_table(
        ["Thành phần", "Cấu hình áp dụng"],
        data["hyper_rows"],
        [5.0 * cm, 11.4 * cm],
        left_cols={0, 1},
        cfg_style=True,
    ))
    story.append(Spacer(1, 0.15 * cm))

    # ---- Section 3 ----
    story.append(Paragraph("3. Huấn luyện DQN với đối thủ cố định", s_h1))
    story.append(Paragraph(
        "Mô hình dqn_fixed được huấn luyện với ngân sách 100.000 ván (seed 1001), đổi ghế 0 và 1 luân phiên sau mỗi "
        "ván để cân bằng vị trí small blind và big blind. Ở mỗi ván, đối thủ được chọn đều từ ba tác tử cố định đã xây "
        "dựng ở tuần 1 (random, check_call, raise_first), giúp bộ nhớ trải nghiệm luôn chứa phân bố ổn định trước cả "
        "lối chơi ngẫu nhiên, thụ động và chủ động tăng cược.",
        s_body,
    ))
    story.append(Paragraph(
        "Để tách biệt hoàn toàn với tập kiểm thử [11, 29, 47], quá trình theo dõi đường học và chọn siêu tham số dùng "
        "tập seed thẩm định riêng [101, 203] (500 lượt chia bài mỗi ghế cho mỗi seed, tương đương 2.000 ván/đối thủ "
        "tại mỗi mốc 10.000 ván). Thử nghiệm ban đầu cho thấy tốc độ học 5e-4 khiến giá trị Q dao động mạnh do phương "
        "sai lớn của kết quả so bài trong Limit Hold’em; khi giảm tốc độ học xuống 1e-4 và tăng chu kỳ đồng bộ mạng "
        "mục tiêu lên 2.000 bước cập nhật, mô hình hội tụ ổn định hơn. Tại mốc 100.000 ván, dqn_fixed đạt trung bình "
        f"thẩm định {fmt_num(data['fx_final_val'], 2, signed=True)} BB/100 (thắng cả ba đối thủ cố định). Mô hình và "
        "nhật ký huấn luyện được lưu tại models/dqn_fixed.pt và logs/train_fixed.json.",
        s_body,
    ))

    # ---- Section 4 ----
    story.append(Paragraph("4. Huấn luyện tự đấu và thử nghiệm điều chỉnh tham số", s_h1))
    story.append(Paragraph(
        "Chế độ self-play (dqn_selfplay) bắt đầu từ mạng khởi tạo mới và không sử dụng các đối thủ đối chứng trong "
        "suốt quá trình huấn luyện. Trong chặng khởi động đầu tiên (trước mốc lưu phiên bản đầu tiên), cả hai ghế hành "
        "động theo chính sách ε-greedy của mạng hiện tại nhưng chỉ thu thập dữ liệu từ một ghế để giữ đúng ngân sách "
        "100.000 ván như dqn_fixed. Sau mỗi chu kỳ snapshot_interval ván, một bản sao đóng băng của mạng được thêm vào "
        "kho đối thủ (tối đa 20 phiên bản) và lưu ra đĩa trong thư mục models/selfplay_snapshots/. Trong mỗi chặng "
        "250 ván, đối thủ tự đấu được giữ cố định và áp dụng mức nhiễu nhỏ ε = 0,05 nhằm giảm biến động và tránh điểm "
        "mù chiến lược [4].",
        s_body,
    ))
    story.append(Paragraph(
        "Để điều chỉnh tham số self-play, 7 cấu hình ứng viên được chạy thử trong tune_selfplay.py (50.000 ván mỗi "
        "cấu hình, seed 2001) và đánh giá hoàn toàn trên tập seed thẩm định [101, 203]. Các yếu tố khảo sát gồm chiến "
        "lược lấy mẫu kho phiên bản (mixed: 50 % bản mới nhất + 50 % ngẫu nhiên các bản cũ; uniform: chọn đều; latest: "
        "chỉ đấu bản mới nhất), chu kỳ lưu phiên bản (2.000, 5.000, 10.000 ván), tốc độ học (1e-4 và 2e-4) và loại "
        "mục tiêu Q (Double DQN so với DQN chuẩn). Dữ liệu đầy đủ được lưu trong logs/ket_qua_thu_nghiem_tham_so.json.",
        s_body,
    ))
    story.append(Spacer(1, 0.1 * cm))
    story.append(make_table(
        ["Cấu hình", "Kho mẫu", "Chu kỳ", "lr", "Mục tiêu Q", "TB BB/100", "Min BB/100", "vs raise_first"],
        data["tuning_rows"],
        [4.1 * cm, 1.5 * cm, 1.5 * cm, 1.1 * cm, 2.0 * cm, 2.0 * cm, 2.1 * cm, 2.1 * cm],
        left_cols={0},
    ))
    story.append(Spacer(1, 0.18 * cm))

    story.append(Paragraph(
        "Kết quả thử nghiệm trên tập thẩm định cho thấy ba xu hướng rõ ràng. Thứ nhất, chiến lược lấy mẫu mixed vượt "
        "trội so với latest và uniform: giữ lại các phiên bản cũ trong kho đối thủ giúp giảm mạnh mức thua ở đối thủ "
        "xấu nhất (từ −60,60 xuống −27,15 BB/100 khi dùng Double DQN). Thứ hai, chu kỳ lưu 5.000 ván cân bằng tốt hơn "
        "giữa tốc độ cập nhật đối thủ và độ ổn định so với 2.000 hoặc 10.000 ván. Thứ ba, trong bối cảnh tự đấu, DQN "
        "chuẩn có lọc hành động hợp lệ (sp_mixed_5k_std_lr1e4) vượt rõ rệt Double DQN ở cả trung bình (+71,80 so với "
        "+36,87 BB/100) lẫn trường hợp xấu nhất (−20,45 so với −27,15 BB/100), do Double DQN có xu hướng ước lượng "
        "thấp và làm tác tử trở nên quá thận trọng khi tự đấu.",
        s_body,
    ))
    story.append(Paragraph(
        "Từ kết quả này, cấu hình sp_mixed_5k_std_lr1e4 được chọn để huấn luyện mô hình self-play chính thức đủ "
        "100.000 ván (seed 1001, cùng ngân sách với dqn_fixed), tạo ra 20 phiên bản snapshot đã lưu và mô hình cuối "
        "models/dqn_selfplay.pt (nhật ký tại logs/train_selfplay.json). Trên tập thẩm định, dù chưa từng gặp "
        f"raise_first khi huấn luyện, hiệu quả của dqn_selfplay trước đối thủ này tăng đều qua các giai đoạn và đạt "
        f"{fmt_num(data['sp_final_rf_val'], 1, signed=True)} BB/100 ở mốc 100.000 ván (trung bình ba đối thủ "
        f"{fmt_num(data['sp_final_val'], 2, signed=True)} BB/100).",
        s_body,
    ))

    img1 = RLImage("figures/duong_hoc_tuan_2.png", width=16.0 * cm, height=6.26 * cm)
    story.append(KeepTogether([
        Spacer(1, 0.15 * cm),
        img1,
        Paragraph(
            "Hình 1. Đường học trên tập seed thẩm định [101, 203] qua 100.000 ván huấn luyện của dqn_fixed và dqn_selfplay.",
            s_cap,
        ),
    ]))

    # ---- Section 5 ----
    story.append(Paragraph("5. Đánh giá và so sánh hai mô hình", s_h1))
    story.append(Paragraph(
        "Hai mô hình chính thức (models/dqn_fixed.pt và models/dqn_selfplay.pt) được đánh giá bằng evaluate_models.py "
        "trên cùng tập seed kiểm thử của tuần 1 là [11, 29, 47] (độc lập với quá trình huấn luyện và điều chỉnh tham "
        "số). Mỗi cặp đấu chạy 1.000 lượt chia bài lặp hai lần đổi vị trí ghế cho mỗi seed, tương đương 6.000 ván/cặp "
        "và tổng cộng 42.000 ván cho 7 cặp đấu (gồm 6 cặp với đối thủ cơ sở và 1 cặp đối đầu trực tiếp). Đơn vị quy "
        "đổi giữ nguyên 1 BB = 2 chip; BB/100 bằng 100 lần trung bình số BB ròng mỗi ván. Hai lần chạy kiểm thử độc "
        "lập cho kết quả trùng khớp hoàn toàn; dữ liệu chi tiết theo từng seed được lưu trong ket_qua_tuan_2.json. "
        "Cột cuối ghi tỷ lệ chọn bốn hành động của tác tử ở cột đầu (R: raise, C: call, Ch: check, F: fold).",
        s_body,
    ))
    story.append(Spacer(1, 0.1 * cm))
    story.append(make_table(
        ["Tác tử", "Đối thủ", "Số ván", "BB/100", "Độ lệch chuẩn", "Tỷ lệ thắng", "Tỷ lệ hành động (%)"],
        data["eval_rows"],
        [2.2 * cm, 2.1 * cm, 1.3 * cm, 1.8 * cm, 1.8 * cm, 1.7 * cm, 5.5 * cm],
        left_cols={0, 1},
    ))

    img2 = RLImage("figures/so_sanh_mo_hinh_tuan_2.png", width=16.0 * cm, height=6.26 * cm)
    story.append(KeepTogether([
        Spacer(1, 0.2 * cm),
        img2,
        Paragraph(
            "Hình 2. So sánh BB/100 (trung bình ± độ lệch chuẩn mẫu qua 3 seed) trên tập kiểm thử [11, 29, 47].",
            s_cap,
        ),
    ]))

    fx = data["fx_map"]
    sp = data["sp_map"]
    h2h = data["h2h"]
    story.append(Paragraph(
        f"Kết quả kiểm thử phản ánh sự khác biệt rõ rệt về chiến lược giữa hai chế độ huấn luyện. Mô hình dqn_fixed "
        f"đạt lợi nhuận dương trước cả ba đối thủ đã xuất hiện khi huấn luyện: {fmt_num(fx['random']['bb_per_100_mean'], 2, signed=True)} "
        f"BB/100 trước random, {fmt_num(fx['check_call']['bb_per_100_mean'], 2, signed=True)} BB/100 trước check_call và "
        f"{fmt_num(fx['raise_first']['bb_per_100_mean'], 2, signed=True)} BB/100 trước raise_first (trung bình "
        f"{fmt_num(data['fx_avg'], 2, signed=True)} BB/100). Tuy nhiên, dqn_fixed chơi theo xu hướng cược dày "
        "(tỷ lệ raise 63,3–72,1 %, tỷ lệ fold chỉ 0,7–1,8 %) để khai thác đặc thù của nhóm đối thủ cố định.",
        s_body,
    ))
    story.append(Paragraph(
        f"Ngược lại, dù hoàn toàn chưa gặp các tác tử đối chứng trong quá trình huấn luyện, dqn_selfplay vẫn đạt "
        f"{fmt_num(sp['random']['bb_per_100_mean'], 2, signed=True)} BB/100 trước random và nổi bật nhất là đạt "
        f"{fmt_num(sp['raise_first']['bb_per_100_mean'], 2, signed=True)} ± {fmt_num(sp['raise_first']['bb_per_100_sample_sd'], 2)} "
        f"BB/100 trước raise_first — cao hơn dqn_fixed hơn 54 BB/100. Khi đối đầu trực tiếp trong 6.000 ván, hai mô "
        f"hình đạt kết quả gần như cân bằng ({fmt_num(h2h['bb_per_100_mean'], 2, signed=True)} ± "
        f"{fmt_num(h2h['bb_per_100_sample_sd'], 2)} BB/100 nghiêng nhẹ về dqn_selfplay). Hạn chế chính quan sát thấy "
        f"là dqn_selfplay thua nhẹ trước check_call ({fmt_num(sp['check_call']['bb_per_100_mean'], 2, signed=True)} "
        "BB/100) do vẫn bỏ bài ở 7,1 % lượt quyết định (RLCard cho phép hành động fold ngay cả khi check miễn phí) và "
        "chưa tăng cược đủ mạnh để khai thác đối thủ hoàn toàn không bao giờ bỏ bài. Ngoài ra, biểu diễn 72 phần tử "
        "của RLCard gộp chung bài riêng và bài chung nên mạng MLP có giới hạn nhất định trong ngân sách 100.000 ván.",
        s_body,
    ))

    # ---- Section 6 ----
    story.append(Paragraph("6. Kế hoạch giai đoạn tiếp theo", s_h1))
    story.append(Paragraph(
        "Giai đoạn tiếp theo tập trung trả lời đầy đủ câu hỏi nghiên cứu và hoàn thiện sản phẩm: (i) thiết kế nhóm đối "
        "thủ kiểm thử chưa từng gặp (held-out) với các phong cách đa dạng hơn (ví dụ chặt-thụ động, rộng-hung hăng và "
        "tác tử theo sức mạnh bài) trên tập seed đánh giá giữ riêng để so sánh khả năng tổng quát hóa giữa dqn_fixed "
        "và dqn_selfplay; (ii) xây dựng giao diện mô phỏng trực quan cho phép người dùng chơi trực tiếp Heads-up Limit "
        "Texas Hold’em với tác tử AI; (iii) tổng hợp toàn bộ kết quả thực nghiệm, phân tích hạn chế và hoàn thiện mã "
        "nguồn cùng báo cáo tổng kết.",
        s_body,
    ))

    # ---- References ----
    story.append(Paragraph("Tài liệu tham khảo", s_h1))
    for text, url in data["refs"]:
        story.append(Paragraph(
            f'{text}<a href="{url}" color="#{LINK_HEX}">[Liên kết]</a>',
            s_ref,
        ))

    doc.build(story, onFirstPage=on_first_page, onLaterPages=on_later_pages)


def main():
    tuning, eval_data, fixed_log, sp_log = load_report_data()
    data = build_sections(tuning, eval_data, fixed_log, sp_log)
    docx_out = Path("Bao_cao_tuan_2_Ta_Dinh_Quoc.docx")
    pdf_out = Path("Bao_cao_tuan_2_Ta_Dinh_Quoc.pdf")
    generate_docx(data, docx_out)
    generate_pdf(data, pdf_out)
    print(f"Generated {docx_out} and {pdf_out}")


if __name__ == "__main__":
    main()

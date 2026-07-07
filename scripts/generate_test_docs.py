"""生成高复杂度测试文档 — 合并单元格/图片/水印/多级列表/页边框/混排"""
import json, os, io
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml, OxmlElement
from PIL import Image, ImageDraw, ImageFont

DATA_DIR = Path(r"D:\contract-review-agent\data")
DOCUMENTS_DIR = DATA_DIR / "documents"
DOCUMENTS_DIR.mkdir(exist_ok=True)

# 生成印章图片
def make_stamp(text, color="red", size=200):
    img = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    # 外圆
    draw.ellipse([10, 10, size-10, size-10], outline=color, width=4)
    # 内圆
    draw.ellipse([25, 25, size-25, size-25], outline=color, width=1)
    # 五角星
    cx, cy = size//2, size//2
    r = 30
    import math
    points = []
    for i in range(5):
        angle = math.pi/2 + i * 4*math.pi/5
        points.append((cx + r*math.cos(angle), cy - r*math.sin(angle)))
    draw.polygon(points, outline=color, fill=color)
    # 文字
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/simsun.ttc", 16)
    except:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0,0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw//2, cy + 40), text, fill=color, font=font)
    return img

STAMP_IMG = make_stamp("合同专用章")
STAMP_PATH = str(DOCUMENTS_DIR / "_stamp.png")
STAMP_IMG.save(STAMP_PATH)

CONTRACTS_DIR = DATA_DIR / "contracts"
contracts = []
for f in sorted(CONTRACTS_DIR.glob("*.json")):
    with open(f, "r", encoding="utf-8") as fp:
        contracts.append(json.load(fp))

PAYMENT_SCHEDULE = [
    ("第1期", "合同签订后3个工作日内", "30%", "¥114,000.00", "预付款", "T+3"),
    ("第2期", "设备到货验收合格后", "40%", "¥152,000.00", "到货款", "T+30"),
    ("第3期", "安装调试完成并稳定运行30天", "25%", "¥95,000.00", "验收款", "T+60"),
    ("第4期", "质保期满（验收后12个月）", "5%", "¥19,000.00", "质保金", "T+420"),
]

DELIVERY_LIST = [
    ("1", "R740机架式服务器", "Dell", "2", "台", "¥58,000.00", "双路Xeon 24核/128GB/4×960GB SSD"),
    ("2", "DS220+存储阵列", "Synology", "1", "台", "¥32,000.00", "8盘位/32TB/双电/双控"),
    ("3", "S5860-48S核心交换机", "H3C", "2", "台", "¥45,000.00", "48口万兆/4口40G/堆叠"),
    ("4", "AP380无线接入点", "H3C", "12", "个", "¥2,800.00", "Wi-Fi 6/2.5G上联/OFDMA"),
    ("5", "42U标准机柜", "图腾", "2", "台", "¥3,500.00", "含PDU/理线器/托盘"),
]

# 法律套话段落（模拟真实合同的大段文字）
BOILERPLATE = (
    "1.1 本合同所述之「交货」系指乙方将合同设备安全运抵甲方指定地点，完成开箱验收、"
    "安装调试及试运行，并经甲方书面确认合格的全过程。设备毁损、灭失的风险自甲方"
    "书面确认合格之日起由乙方转移至甲方，但所有权保留条款另有约定的除外。"
    "\n\n"
    "1.2 乙方保证其向甲方交付的合同设备为全新、未曾使用且符合本合同约定的原厂正品。"
    "乙方应确保合同设备不存在任何抵押、质押、留置或其他权利负担，亦不存在侵犯任何"
    "第三方知识产权、商业秘密或其他合法权益的情形。如因前述情形导致甲方遭受任何"
    "索赔、诉讼、仲裁或行政处罚，乙方应承担全部责任并赔偿甲方因此遭受的全部损失"
    "（包括但不限于赔偿款、罚款、律师费、诉讼费、差旅费等）。"
    "\n\n"
    "1.3 质量保证期为设备验收合格之日起【24】个月。质量保证期内，因设备自身质量问题"
    "导致的故障，乙方应在接到甲方通知后【4】小时内响应，【24】小时内到达现场处理，"
    "【48】小时内排除故障或提供不低于原配置的替换设备。同一设备在质量保证期内累计"
    "发生【3】次及以上故障的，甲方有权要求乙方免费更换同型号全新设备，乙方不得拒绝。"
)

# 违约条款模板
LIABILITY_CLAUSE = (
    "8.1 除本合同另有约定外，任何一方违反本合同任何约定的，违约方应向守约方支付"
    "本合同总金额【20%】的违约金。违约金不足以弥补守约方损失的，违约方还应赔偿"
    "守约方的实际损失（包括但不限于直接损失、间接损失、预期利益损失及为实现债权"
    "而支出的合理费用）。"
    "\n\n"
    "8.2 乙方逾期交付设备的，每逾期一日应按逾期交付设备价款的【0.5%】向甲方支付"
    "违约金。逾期超过【30】日的，甲方有权单方解除本合同，乙方除返还已收取的全部"
    "款项外，还应按本合同总金额的【30%】向甲方支付违约金。"
    "\n\n"
    "8.3 乙方交付的设备经三次维修或更换后仍无法满足合同约定的技术指标的，视为乙方"
    "根本违约，甲方有权解除本合同并要求乙方承担前款约定的违约责任。"
)


def add_watermark(doc, text="机密·草案"):
    """添加水印"""
    section = doc.sections[0]
    header = section.header
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.size = Pt(48)
    run.font.color.rgb = RGBColor(230, 230, 230)
    # 旋转文字效果通过字符间距近似


def merge_cells(table, row_start, col_start, row_end, col_end):
    """合并单元格"""
    cell = table.cell(row_start, col_start)
    cell_end = table.cell(row_end, col_end)
    cell.merge(cell_end)
    return cell


def shade_cells(row, color="1F4E79"):
    """给行加背景色"""
    for cell in row.cells:
        shading = OxmlElement('w:shd')
        shading.set(qn('w:fill'), color)
        shading.set(qn('w:val'), 'clear')
        cell._tc.get_or_add_tcPr().append(shading)


def add_page_border(section):
    """添加页边框"""
    sectPr = section._sectPr
    pgBorders = OxmlElement('w:pgBorders')
    pgBorders.set(qn('w:offsetFrom'), 'page')
    for border_name in ['top', 'left', 'bottom', 'right']:
        border = OxmlElement(f'w:{border_name}')
        border.set(qn('w:val'), 'single')
        border.set(qn('w:sz'), '12')
        border.set(qn('w:space'), '24')
        border.set(qn('w:color'), '1F4E79')
        pgBorders.append(border)
    sectPr.append(pgBorders)


for c in contracts:
    cid = c["id"]
    parties = c.get("parties", {})
    title = c.get("title", "合同")
    amount = c.get("amount", 0)
    sign_date = c.get("sign_date", "")

    doc = Document()

    # ── 全局样式 ──
    style = doc.styles['Normal']
    style.font.name = '宋体'
    style.font.size = Pt(11)
    style.paragraph_format.line_spacing = 1.5

    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)

    # ── 页边框 ──
    add_page_border(section)

    # ── 水印 ──
    add_watermark(doc, "机 密 · 草 案")

    # ═══ 页眉 ═══
    header = section.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = hp.add_run(f"星辰科技有限公司")
    run.font.size = Pt(7.5)
    run.font.color.rgb = RGBColor(100, 100, 100)
    run = hp.add_run(f" | 合同编号：{cid} | 版本：V1.0")
    run.font.size = Pt(7.5)
    run.font.color.rgb = RGBColor(150, 150, 150)
    # 页眉下方横线
    pPr = hp._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '4')
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), '999999')
    pBdr.append(bottom)
    pPr.append(pBdr)

    # ═══ 页脚 ═══
    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run("机密文件 · 仅供内部审批使用 · 未经授权不得外传")
    run.font.size = Pt(6.5)
    run.font.color.rgb = RGBColor(180, 180, 180)
    run.font.italic = True
    fp2 = footer.add_paragraph()
    fp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = fp2.add_run(f"星辰科技有限公司 | {cid} | 第 PAGE 页 / 共 NUMPAGES 页")
    run2.font.size = Pt(6.5)
    run2.font.color.rgb = RGBColor(180, 180, 180)

    # ═══ 封面区 ═══
    for _ in range(3):
        doc.add_paragraph()
    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title_para.add_run(title)
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(0, 51, 102)
    run.font.name = '黑体'

    doc.add_paragraph()
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = sub.add_run(f"（合同编号：{cid}）")
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(100, 100, 100)

    doc.add_paragraph()
    doc.add_paragraph()

    # 封面信息表格（合并单元格）
    cover_table = doc.add_table(rows=5, cols=4)
    cover_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cover_labels = [
        ("甲方（采购方）", "星辰科技有限公司", "法定代表人", "________"),
        ("乙方（供应方）", list(parties.values())[1] if len(parties)>1 else "________", "法定代表人", "________"),
        ("合同金额", f"人民币 ¥{amount:,.0f} 元整" if amount else "________", "签署日期", sign_date or "________"),
        ("合同类型", c.get("type", "________"), "合同期限", "自签署之日起至质保期满"),
        ("联系方式", "________", "电子邮箱", "________"),
    ]
    for i, (l1, v1, l2, v2) in enumerate(cover_labels):
        row = cover_table.rows[i]
        row.cells[0].text = l1
        row.cells[1].text = v1
        row.cells[2].text = l2
        row.cells[3].text = v2
        for j, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    r.font.size = Pt(10)
                    if j in (0, 2):
                        r.bold = True
    # 合并第一行后两列
    merge_cells(cover_table, 3, 2, 3, 3)

    doc.add_page_break()

    # ═══ 正文 ═══
    # 大标题
    h = doc.add_paragraph("第一条  总  则", style='Heading 1')
    for run in h.runs:
        run.font.color.rgb = RGBColor(0, 51, 102)

    # 套话段落（包含多级编号、粗体混排）
    clauses_text = BOILERPLATE
    for para_text in clauses_text.split("\n\n"):
        if not para_text.strip():
            continue
        lines = para_text.strip().split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Cm(0.7)
            # 粗体编号
            if line[0].isdigit():
                dot_idx = line.index(" ") if " " in line else 4
                run = p.add_run(line[:dot_idx+1])
                run.bold = True
                run.font.size = Pt(11)
                run = p.add_run(line[dot_idx+1:])
                run.font.size = Pt(11)
            else:
                run = p.add_run(line)
                run.font.size = Pt(11)

    doc.add_paragraph()

    # ═══ 各条款（带多级编号和混排）═══
    for s in c.get("sections", []):
        idx = '二三四五六七八九'[s['num']-1] if 1 < s['num'] <= 9 else str(s['num'])
        h = doc.add_paragraph(f"第{idx}条  {s['title']}", style='Heading 2')
        for run in h.runs:
            run.font.color.rgb = RGBColor(0, 51, 102)

        # 正文（首行缩进）
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.7)
        run = p.add_run(s["content"])
        run.font.size = Pt(11)

        # 子条款（多级编号）
        sub_items = [
            (f"{s['num']}.1", f"本条款所述义务应在合同生效后【{s['num']*5}】个工作日内履行完毕，"
             f"具体履行方式和期限由双方以书面形式另行确认。"),
            (f"{s['num']}.2", "如因不可抗力导致本条款无法履行的，受影响方应在不可抗力事件"
             "发生后【7】个工作日内书面通知对方，并提供相关证明文件。"),
        ]
        for num, text in sub_items[: (2 if s['num'] <= 5 else 1)]:
            p2 = doc.add_paragraph()
            p2.paragraph_format.left_indent = Cm(1.2)
            run = p2.add_run(f"{num}  ")
            run.bold = True
            run.font.size = Pt(10)
            run = p2.add_run(text)
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(60, 60, 60)

            # 三级子项
            sub3 = doc.add_paragraph()
            sub3.paragraph_format.left_indent = Cm(2.0)
            run = sub3.add_run(f"{num}.1  本款所称")
            run.italic = True
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(80, 80, 80)
            run = sub3.add_run('"不可抗力"')
            run.underline = True
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(80, 80, 80)
            run = sub3.add_run(
                "系指不能预见、不能避免并不能克服的客观情况，包括但不限于"
                "地震、台风、洪水、战争、政府行为等。"
            )
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(80, 80, 80)

        doc.add_paragraph()

    # ═══ 付款计划表（合并单元格 + 着色表头）═══
    doc.add_page_break()
    h = doc.add_paragraph("附件一：付款计划", style='Heading 1')
    for run in h.runs:
        run.font.color.rgb = RGBColor(0, 51, 102)
    doc.add_paragraph()

    pay_headers = ["付款节点", "付款条件", "比例", "金额", "备注", "预计时间"]
    pay_table = doc.add_table(rows=1 + len(PAYMENT_SCHEDULE) + 1, cols=len(pay_headers))
    pay_table.style = 'Table Grid'
    pay_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # 表头
    for i, h_text in enumerate(pay_headers):
        cell = pay_table.rows[0].cells[i]
        cell.text = h_text
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(9)
                run.font.color.rgb = RGBColor(255, 255, 255)
    shade_cells(pay_table.rows[0], "1F4E79")

    # 数据行（交替背景色）
    for r_idx, row_data in enumerate(PAYMENT_SCHEDULE):
        for c_idx, val in enumerate(row_data):
            cell = pay_table.rows[r_idx + 1].cells[c_idx]
            cell.text = val
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(9)
        if r_idx % 2 == 1:
            shade_cells(pay_table.rows[r_idx + 1], "D6E4F0")

    # 合计行（合并单元格）
    total_row = pay_table.rows[-1]
    total_row.cells[0].text = "合计"
    merge_cells(pay_table, len(PAYMENT_SCHEDULE)+1, 0, len(PAYMENT_SCHEDULE)+1, 1)
    total_row.cells[2].text = "100%"
    total_row.cells[3].text = f"¥{amount:,.0f}" if amount else "________"
    total_row.cells[4].text = "—"
    total_row.cells[5].text = "—"
    for cell in total_row.cells:
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(9)
    shade_cells(total_row, "E8E8E8")

    doc.add_paragraph()

    # ═══ 交付清单表（合并单元格 + 着色）═══
    h = doc.add_paragraph("附件二：交付清单", style='Heading 1')
    for run in h.runs:
        run.font.color.rgb = RGBColor(0, 51, 102)
    doc.add_paragraph()

    del_headers = ["序号", "设备名称", "品牌/型号", "数量", "单位", "单价", "技术参数"]
    del_table = doc.add_table(rows=1 + len(DELIVERY_LIST) + 1, cols=len(del_headers))
    del_table.style = 'Table Grid'
    del_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, h_text in enumerate(del_headers):
        cell = del_table.rows[0].cells[i]
        cell.text = h_text
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(8.5)
                run.font.color.rgb = RGBColor(255, 255, 255)
    shade_cells(del_table.rows[0], "2E75B6")

    for r_idx, row_data in enumerate(DELIVERY_LIST):
        for c_idx, val in enumerate(row_data):
            cell = del_table.rows[r_idx + 1].cells[c_idx]
            cell.text = val
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx != 6 else WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    run.font.size = Pt(8)
        if r_idx % 2 == 1:
            shade_cells(del_table.rows[r_idx + 1], "E8F0FE")

    # 合计行 — 合并 序+名称+型号
    total_row2 = del_table.rows[-1]
    merge_cells(del_table, len(DELIVERY_LIST)+1, 0, len(DELIVERY_LIST)+1, 2)
    total_row2.cells[0].text = "合计"
    # 总数量
    total_qty = sum(int(r[3]) for r in DELIVERY_LIST)
    total_price = sum(float(r[5].replace("¥","").replace(",","")) for r in DELIVERY_LIST)
    total_row2.cells[3].text = str(total_qty)
    total_row2.cells[4].text = "—"
    total_row2.cells[5].text = f"¥{total_price:,.2f}"
    total_row2.cells[6].text = "以实际交付验收数量为准"
    for cell in total_row2.cells:
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(8)
    shade_cells(total_row2, "E8E8E8")

    doc.add_paragraph()

    # ═══ 违约条款 ═══
    h = doc.add_paragraph("第八条  违约责任", style='Heading 1')
    for run in h.runs:
        run.font.color.rgb = RGBColor(0, 51, 102)
    for para_text in LIABILITY_CLAUSE.split("\n\n"):
        if not para_text.strip():
            continue
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.7)
        for line in para_text.strip().split("\n"):
            run = p.add_run(line.strip())
            run.font.size = Pt(11)
    doc.add_paragraph()

    # ═══ 签章页 ═══
    doc.add_page_break()
    for _ in range(4):
        doc.add_paragraph()
    sig_title = doc.add_paragraph()
    sig_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = sig_title.add_run("签  章  页")
    run.bold = True
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor(0, 51, 102)

    doc.add_paragraph()
    doc.add_paragraph()

    for role, name in parties.items():
        p = doc.add_paragraph(f"{role}（盖章）：{name}")
        p.paragraph_format.space_before = Pt(12)
        for run in p.runs:
            run.font.size = Pt(12)
            run.bold = True

        # 插入印章图片
        try:
            img_para = doc.add_paragraph()
            img_para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = img_para.add_run()
            run.add_picture(STAMP_PATH, width=Inches(1.2))
        except:
            pass

        p2 = doc.add_paragraph("法定代表人或授权代表签字：______________")
        p2.paragraph_format.left_indent = Cm(1.5)
        p3 = doc.add_paragraph("日期：________年____月____日")
        p3.paragraph_format.left_indent = Cm(1.5)
        doc.add_paragraph()
        doc.add_paragraph()

    doc.add_paragraph()
    # 脚注式免责声明
    disc = doc.add_paragraph()
    disc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = disc.add_run("* 本签章页为合同不可分割的组成部分，与合同正文具有同等法律效力。")
    run.font.size = Pt(7.5)
    run.font.color.rgb = RGBColor(150, 150, 150)
    run.italic = True
    run2 = disc.add_run("\n* 合同一式【肆】份，甲方执【贰】份，乙方执【贰】份，具有同等法律效力。")
    run2.font.size = Pt(7.5)
    run2.font.color.rgb = RGBColor(150, 150, 150)
    run2.italic = True

    docx_path = DOCUMENTS_DIR / f"{cid}.docx"
    doc.save(str(docx_path))
    print(f"✅ {cid}: DOCX={docx_path.stat().st_size}B", end="")

    # ═══════════════════════════════════════════
    # PDF — 同复杂度
    # ═══════════════════════════════════════════
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    class ContractPDF(FPDF):
        def __init__(self, cid, font_name):
            super().__init__()
            self.cid = cid
            self.fn = font_name
            self.set_auto_page_break(auto=True, margin=20)

        def header(self):
            if self.page_no() > 1:
                self.set_font(self.fn, "", 7)
                self.set_text_color(120, 120, 120)
                self.cell(0, 5, f"星辰科技有限公司 | 合同编号：{self.cid} | V1.0",
                         new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="R")
                self.set_draw_color(180, 180, 180)
                self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
                self.ln(3)

        def footer(self):
            self.set_y(-15)
            self.set_font(self.fn, "", 6.5)
            self.set_text_color(160, 160, 160)
            self.cell(0, 5, "机密文件 · 仅供内部审批使用 · 未经授权不得外传",
                     align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.cell(0, 4, f"星辰科技有限公司 | {self.cid} | 第 {self.page_no()} 页",
                     align="C")

        def section_title(self, text, size=14):
            self.set_font(self.fn, "B", size)
            self.set_text_color(0, 51, 102)
            self.cell(0, 8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            self.ln(2)

        def body_text(self, text, size=9.5, indent=5):
            self.set_font(self.fn, "", size)
            self.set_text_color(40, 40, 40)
            self.set_x(self.l_margin + indent)
            self.multi_cell(self.w - self.l_margin - self.r_margin - indent, 5, text)
            self.ln(1)

        def colored_table(self, headers, rows, col_widths, header_color=(31, 78, 121)):
            self.set_font(self.fn, "B", 7.5)
            self.set_fill_color(*header_color)
            self.set_text_color(255, 255, 255)
            for i, h in enumerate(headers):
                self.cell(col_widths[i], 6, h, border=1, fill=True, align="C")
            self.ln()
            self.set_font(self.fn, "", 7)
            for r_idx, row in enumerate(rows):
                if r_idx % 2 == 1:
                    self.set_fill_color(214, 228, 240)
                    fill = True
                else:
                    fill = False
                self.set_text_color(40, 40, 40)
                for i, val in enumerate(row):
                    self.cell(col_widths[i], 5.5, str(val), border=1, fill=fill, align="C")
                self.ln()

    fn = "Helvetica"

    pdf = ContractPDF(cid, fn)

    # 在实例上加载 CJK 字体
    for fp in ["C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/msyh.ttc",
               "C:/Windows/Fonts/simhei.ttf"]:
        if os.path.exists(fp):
            try:
                pdf.add_font("CJK", fname=fp)
                pdf.add_font("CJK", "B", fname=fp)
                pdf.fn = "CJK"
                fn = "CJK"
                break
            except:
                continue

    pdf.add_page()

    # ── 封面 ──
    pdf.ln(35)
    pdf.set_font(fn, "B", 24)
    pdf.set_text_color(0, 51, 102)
    pdf.cell(0, 12, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.ln(5)
    pdf.set_font(fn, "", 11)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"（合同编号：{cid}）", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.ln(20)

    # 封面表格
    cover_data = [
        ("甲方（采购方）", list(parties.keys())[0] if parties else "________",
         "法定代表人", "________"),
        ("乙方（供应方）", list(parties.values())[0] if parties else "________",
         "法定代表人", "________"),
        ("合同金额", f"¥{amount:,.0f}" if amount else "________",
         "签署日期", sign_date or "________"),
    ]
    cw = [32, 55, 28, 55]
    pdf.set_font(fn, "B", 8.5)
    for row in cover_data:
        for i in range(2):
            pdf.set_fill_color(240, 244, 248)
            pdf.cell(cw[i*2], 7, row[i*2], border=1, fill=True)
            pdf.set_fill_color(255, 255, 255)
            pdf.cell(cw[i*2+1], 7, row[i*2+1], border=1, fill=True)
        pdf.ln()

    pdf.add_page()

    # ── 总则 ──
    pdf.section_title("第一条  总  则")
    for para_text in BOILERPLATE.split("\n\n"):
        if para_text.strip():
            pdf.body_text(para_text.strip().replace("\n", " "))
    pdf.ln(4)

    # ── 各条款 ──
    for s in c.get("sections", []):
        idx = '二三四五六七八九'[s['num']-1] if 1 < s['num'] <= 9 else str(s['num'])
        pdf.section_title(f"第{idx}条  {s['title']}", 12)
        pdf.body_text(s["content"][:400])

        sub_items = [
            f"{s['num']}.1  本条款义务应在合同生效后【{s['num']*5}】个工作日内履行完毕。",
            f"{s['num']}.2  因不可抗力无法履行的，受影响方应在7个工作日内书面通知对方。"
        ]
        for item in sub_items[: (2 if s['num'] <= 5 else 1)]:
            pdf.set_font(fn, "B", 8)
            pdf.set_text_color(60, 60, 60)
            pdf.set_x(pdf.l_margin + 10)
            pdf.cell(0, 5, item, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

    # ── 付款计划表 ──
    pdf.add_page()
    pdf.section_title("附件一：付款计划", 14)
    pdf.ln(3)
    pay_headers = ["节点", "付款条件", "比例", "金额", "备注", "时间"]
    pay_rows = [list(r) for r in PAYMENT_SCHEDULE]
    pay_rows.append(["合计", "—", "100%", f"¥{amount:,.0f}" if amount else "—", "—", "—"])
    pdf.colored_table(pay_headers, pay_rows, [22, 48, 16, 28, 22, 16])
    pdf.ln(8)

    # ── 交付清单表 ──
    pdf.section_title("附件二：交付清单", 14)
    pdf.ln(3)
    del_headers = ["序号", "设备名称", "品牌/型号", "数量", "单位", "单价"]
    del_rows = [list(r[:3]) + list(r[3:6]) for r in DELIVERY_LIST]
    total_qty = sum(int(r[3]) for r in DELIVERY_LIST)
    total_price = sum(float(r[5].replace("¥","").replace(",","")) for r in DELIVERY_LIST)
    del_rows.append(["合计", "—", "—", str(total_qty), "—", f"¥{total_price:,.2f}"])
    pdf.colored_table(del_headers, del_rows, [10, 36, 36, 14, 12, 32])
    pdf.ln(8)

    # ── 违约责任 ──
    pdf.section_title("第八条  违约责任", 14)
    for para_text in LIABILITY_CLAUSE.split("\n\n"):
        if para_text.strip():
            pdf.body_text(para_text.strip().replace("\n", " "))

    # ── 签章页 ──
    pdf.add_page()
    pdf.ln(30)
    pdf.set_font(fn, "B", 18)
    pdf.set_text_color(0, 51, 102)
    pdf.cell(0, 12, "签  章  页", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.ln(25)

    pdf.set_font(fn, "", 11)
    pdf.set_text_color(40, 40, 40)
    for role, name in parties.items():
        pdf.cell(0, 8, f"{role}（盖章）：{name}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        # 插入印章
        pdf.ln(15)
        if os.path.exists(STAMP_PATH):
            pdf.image(STAMP_PATH, x=pdf.w - 50, y=pdf.get_y() - 35, w=30)
        pdf.cell(0, 8, "授权代表签字：______________", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.cell(0, 8, "日期：________年____月____日", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(15)

    # 脚注
    pdf.set_font(fn, "", 6.5)
    pdf.set_text_color(150, 150, 150)
    pdf.cell(0, 4, "* 本签章页为合同不可分割的组成部分，与合同正文具有同等法律效力。",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.cell(0, 4, "* 合同一式肆份，甲方执贰份，乙方执贰份，具有同等法律效力。",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")

    pdf_path = DOCUMENTS_DIR / f"{cid}.pdf"
    pdf.output(str(pdf_path))
    print(f"  PDF={pdf_path.stat().st_size}B")

print(f"\n✅ 完成：{len(contracts)} 份高复杂度 DOCX → {DOCUMENTS_DIR}")

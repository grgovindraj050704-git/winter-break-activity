from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, KeepTogether, HRFlowable)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "literature_review_and_problem_statement.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

PAGE_W, PAGE_H = A4
NAVY = colors.HexColor("#173B3A")
GREEN = colors.HexColor("#3F7D5A")
PALE = colors.HexColor("#EDF4EF")
INK = colors.HexColor("#253238")
MUTED = colors.HexColor("#627276")
AMBER = colors.HexColor("#B9812D")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="DocTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=23, leading=28, textColor=NAVY, alignment=TA_LEFT, spaceAfter=6))
styles.add(ParagraphStyle(name="SubTitle", parent=styles["Normal"], fontName="Helvetica",
    fontSize=10, leading=14, textColor=MUTED, spaceAfter=15))
styles.add(ParagraphStyle(name="Section", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=16, leading=20, textColor=NAVY, spaceBefore=5, spaceAfter=8, keepWithNext=True))
styles.add(ParagraphStyle(name="SubSection", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=11, leading=14, textColor=GREEN, spaceBefore=9, spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle(name="BodyX", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=9.4, leading=14, textColor=INK, spaceAfter=7))
styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=10.2, leading=16, textColor=INK, spaceAfter=2))
styles.add(ParagraphStyle(name="TableHead", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=8, leading=10, textColor=colors.white))
styles.add(ParagraphStyle(name="TableCell", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=7.55, leading=10.2, textColor=INK))
styles.add(ParagraphStyle(name="TableStudy", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=7.6, leading=10.2, textColor=NAVY))
styles.add(ParagraphStyle(name="Reference", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=8.1, leading=11.3, textColor=INK, leftIndent=13, firstLineIndent=-13,
    spaceAfter=6, splitLongWords=True))
styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontName="Helvetica",
    fontSize=8, leading=11, textColor=MUTED))

def para(text, style="BodyX"):
    return Paragraph(text, styles[style])

def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D9E4DE"))
    canvas.setLineWidth(.6)
    canvas.line(doc.leftMargin, PAGE_H-15*mm, PAGE_W-doc.rightMargin, PAGE_H-15*mm)
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColor(GREEN)
    canvas.drawString(doc.leftMargin, PAGE_H-11.5*mm, "AGRISENSE CLOUD  /  PROJECT SUBMISSION")
    canvas.setStrokeColor(colors.HexColor("#D9E4DE"))
    canvas.line(doc.leftMargin, 13*mm, PAGE_W-doc.rightMargin, 13*mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(doc.leftMargin, 8.5*mm, "Literature review and problem statement")
    canvas.drawRightString(PAGE_W-doc.rightMargin, 8.5*mm, f"Page {doc.page}")
    canvas.restoreState()

doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=17*mm, leftMargin=17*mm,
    topMargin=21*mm, bottomMargin=19*mm, title="Literature Review and Problem Statement - AgriSense Cloud",
    author="AgriSense Cloud Project", subject="Smart Agriculture Monitoring and Irrigation Prediction")

story = []
story.append(Spacer(1, 4*mm))
story.append(para("Cloud-Based Smart Agriculture<br/>Monitoring and Prediction System", "DocTitle"))
story.append(para("LITERATURE REVIEW  |  PROBLEM STATEMENT  |  22 OCTOBER 2026", "SubTitle"))
story.append(HRFlowable(width="100%", thickness=2, color=AMBER, spaceBefore=0, spaceAfter=12))
story.append(para("1. Problem Statement", "Section"))
problem = ("Farmers need timely irrigation decisions from changing soil and weather conditions, but sensor readings can be difficult to interpret consistently and fixed schedules may ignore current field conditions. This project develops a cloud-ready monitoring and decision-support prototype that visualizes soil moisture, temperature, humidity, and rainfall, then evaluates whether these four features can distinguish low irrigation need from medium/high need. Because the available public competition dataset is model-generated and omits important local crop, soil, and management context in the reduced feature set, the prototype demonstrates a reproducible analysis workflow rather than claiming validated recommendations for real farms.")
callout = Table([[para(problem, "Callout")]], colWidths=[PAGE_W-34*mm])
callout.setStyle(TableStyle([
    ("BACKGROUND", (0,0),(-1,-1), PALE), ("BOX", (0,0),(-1,-1), .7, colors.HexColor("#C8DACE")),
    ("LINEBEFORE", (0,0),(0,-1), 3, GREEN), ("LEFTPADDING", (0,0),(-1,-1), 12),
    ("RIGHTPADDING", (0,0),(-1,-1), 12), ("TOPPADDING", (0,0),(-1,-1), 11),
    ("BOTTOMPADDING", (0,0),(-1,-1), 10),
]))
story.extend([callout, Spacer(1, 14), para("2. Literature Review", "Section")])
story.append(para("Recent work connects field sensing with cloud or edge services and applies machine learning to crop selection, quality monitoring, yield estimation, and irrigation decisions. These tasks use different labels and datasets, so published scores should not be compared as if they measured the same prediction problem. The studies below inform the prototype architecture and expose a recurring need for local validation, clear data provenance, and reproducible evaluation.", "BodyX"))

studies = [
 ("1. Gomez et al. (2022)<br/><i>FARMIT</i>", "Uses machine learning and deep learning with IoT measurements for continuous crop-quality assessment. It supports the use of repeated sensing linked to analytics.", "Crop quality is not irrigation need; its results should not be transferred across tasks."),
 ("2. Vashisht et al. (2022)<br/><i>IoT framework for precision agriculture</i>", "Describes IoT measurement and crop prediction from environmental and soil inputs. It motivates a modular sensor-to-backend design.", "Classifier results depend on dataset composition and require independent reproduction."),
 ("3. Frontiers study (2023)<br/><i>Fields talks</i>", "Presents a real-time cloud-enabled IoT crop-management platform, illustrating remote access and integration of farm data.", "A platform demonstration alone does not establish long-term agronomic impact."),
 ("4. Rani et al. (2023)<br/><i>Optimal crop selection</i>", "Uses weather and soil attributes for crop recommendations and demonstrates structured environmental decision support.", "Crop suitability and irrigation scheduling are distinct prediction targets."),
 ("5. Islam et al. (2023)<br/><i>Ensemble crop recommendation</i>", "Applies ensemble machine learning to suitable crop cultivation, motivating model benchmarking.", "Regional crop labels can limit transfer to other climates and management practices."),
 ("6. Kaur, Bhatt &amp; Raja (2024)<br/><i>Hybrid IoT irrigation</i>", "Describes an IoT irrigation prototype in Rajasthan with sensor inputs and evaluation of common classifiers.", "Reported performance is tied to the study's data and deployment setting."),
 ("7. Sharma &amp; Rathore (2024)<br/><i>Cloud crop-yield prediction</i>", "Combines CNN/RNN methods with sensor and crop-growth data for yield prediction in a cloud-based system.", "Yield prediction differs from binary irrigation classification and uses different metrics."),
 ("8. Cloud/IoT water management (2024)", "Describes cloud and IoT integration for smart irrigation and water management.", "Operational benefits depend on the local crop, water, and deployment conditions."),
 ("9. AIoT architecture review (2024)", "Reviews architectures and applications for AIoT in smart agriculture, including water and soil management.", "A broad review identifies directions but does not validate this prototype's model."),
 ("10. Leo et al. (2024)<br/><i>ML for smart irrigation</i>", "Reviews machine learning for irrigation and soil-moisture prediction, including heterogeneous sensor data challenges.", "The evidence base uses varied tasks, splits, and metrics that need careful interpretation."),
]
table_data = [[para("Study", "TableHead"), para("Approach and relevance", "TableHead"), para("Limitation / implication", "TableHead")]]
for a,b,c in studies:
    table_data.append([para(a,"TableStudy"), para(b,"TableCell"), para(c,"TableCell")])
story.append(PageBreak())
story.append(para("Literature Review | Study Comparison", "SubSection"))
tbl = Table(table_data, colWidths=[38*mm, 79*mm, 62*mm], repeatRows=1, hAlign="LEFT")
tbl.setStyle(TableStyle([
    ("BACKGROUND",(0,0),(-1,0),NAVY), ("VALIGN",(0,0),(-1,-1),"TOP"),
    ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#D6E0DC")),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F5F8F6")]),
    ("LEFTPADDING",(0,0),(-1,-1),6), ("RIGHTPADDING",(0,0),(-1,-1),6),
    ("TOPPADDING",(0,0),(-1,-1),6), ("BOTTOMPADDING",(0,0),(-1,-1),6),
]))
story.append(tbl)
story.append(Spacer(1, 9))
story.append(para("2.1 Synthesis and research gap", "SubSection"))
story.append(para("The literature supports a layered workflow in which sensors and edge devices acquire measurements, networks transmit them, cloud services store and analyze them, and dashboards return decision support to people. Crop recommendation, crop-yield estimation, crop health, and irrigation need remain distinct tasks. Reported performance varies with data source, labels, geography, and evaluation design, making direct numerical comparisons unreliable. This project addresses a practical reproducibility gap by documenting the data transformation, evaluating multiple models against a simple baseline, and clearly separating a runnable prototype from validated farm recommendations.", "BodyX"))
story.append(PageBreak())
story.append(para("3. References", "Section"))
story.append(para("Ten recent research sources informing the review (2022-2024). DOI links are clickable where available.", "BodyX"))

refs = [
 ("Gomez, A. L. P., Lopez-de-Teruel, P. E., Ruiz, A., &amp; Garcia-Mateos, G. (2022). FARMIT: Continuous assessment of crop quality using machine learning and deep learning techniques for IoT-based smart farming. <i>Cluster Computing, 25</i>, 2163-2178.", "https://doi.org/10.1007/s10586-021-03489-9"),
 ("Vashisht, V., et al. (2022). IoT framework for measurement and precision agriculture: Predicting the crop using machine learning algorithms. <i>Technologies, 10</i>(1), 13.", "https://doi.org/10.3390/technologies10010013"),
 ("Towards making the fields talks: A real-time cloud enabled IoT crop management platform for smart agriculture. (2023). <i>Frontiers in Plant Science, 13</i>, 1030168.", "https://doi.org/10.3389/fpls.2022.1030168"),
 ("Rani, S., et al. (2023). Machine learning-based optimal crop selection system in smart agriculture. <i>Scientific Reports, 13</i>, 15997.", "https://doi.org/10.1038/s41598-023-42356-y"),
 ("Islam, M. A., et al. (2023). Ensemble machine learning-based recommendation system for effective prediction of suitable agricultural crop cultivation. <i>Frontiers in Plant Science, 14</i>, 1234555.", "https://doi.org/10.3389/fpls.2023.1234555"),
 ("Kaur, A., Bhatt, D. P., &amp; Raja, L. (2024). Developing a hybrid irrigation system for smart agriculture using IoT sensors and machine learning in Sri Ganganagar, Rajasthan. <i>Journal of Sensors, 2024</i>, 6676907.", "https://doi.org/10.1155/2024/6676907"),
 ("Sharma, A. K., &amp; Rathore, A. S. (2024). Design and implementation of a cloud-based smart agriculture system for crop yield prediction using a hybrid deep learning algorithm. <i>Current Agriculture Research Journal, 12</i>(2).", "https://doi.org/10.12944/CARJ.12.2.17"),
 ("Enhancing water management in smart agriculture: A cloud and IoT-based smart irrigation system. (2024). <i>Results in Engineering</i>.", "https://doi.org/10.1016/j.rineng.2024.102283"),
 ("Artificial intelligence of things (AIoT) for smart agriculture: A review of architectures, technologies and solutions. (2024). <i>Journal of Network and Computer Applications</i>.", "https://doi.org/10.1016/j.jnca.2024.103905"),
 ("Leo, M., et al. (2024). Machine learning for smart irrigation in agriculture: How far along are we? Review article.", "https://purecircles.uni-hohenheim.de/fileadmin/einrichtungen/purecircles/Dateien/Marco_leo-2024-Machine_Learning_for_Smart_Irrigation_in_Agriculture.pdf"),
]
for i,(citation,url) in enumerate(refs,1):
    link = f'<link href="{escape(url)}" color="#3F7D5A">{escape(url.replace("https://doi.org/","doi:"))}</link>'
    story.append(para(f"{i}. {citation} {link}", "Reference"))
story.append(Spacer(1, 5))
story.append(para("Note: The studies address different prediction tasks and datasets. Their reported metrics are not directly comparable to the prototype experiment. Full implementation methodology and results are documented separately in the project research paper and report.", "Small"))

doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
print(OUT)

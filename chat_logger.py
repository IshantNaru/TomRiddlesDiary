import os
import re
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib.units import inch


class ChatLogger:
    def __init__(self, model_name: str, save_dir: str = "chat_logs"):
        self.model_name = model_name
        self.save_dir = save_dir
        self.turns = []
        os.makedirs(save_dir, exist_ok=True)

    def add_turn(self, query: str, response: str):
        self.turns.append({"query": query, "response": response})

    # ------------------------------------------------------------------
    # Markdown → ReportLab helper
    # ------------------------------------------------------------------

    def _md_to_rl(self, text: str) -> str:
        """Convert basic markdown inline syntax to ReportLab XML tags."""
        # **bold** → <b>bold</b>
        text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
        # *italic* → <i>italic</i>  (only single asterisks left after bold pass)
        text = re.sub(r'\*(.+?)\*', r'<i>\1</i>', text)
        # escape any bare & that aren't already part of an XML entity
        text = re.sub(r'&(?!amp;|lt;|gt;|nbsp;|#)', '&amp;', text)
        return text

    def _build_paragraphs(self, text: str, styles: dict) -> list:
        """
        Split a response into a list of ReportLab flowables,
        handling headings, bullet points, numbered lists, and plain text.
        """
        flowables = []
        lines = text.splitlines()

        for line in lines:
            stripped = line.strip()
            if not stripped:
                flowables.append(Spacer(1, 4))
                continue

            # Numbered list:  "1. item" or "1) item"
            num_match = re.match(r'^(\d+)[.)]\s+(.*)', stripped)
            if num_match:
                number = num_match.group(1)
                content = self._md_to_rl(num_match.group(2))
                flowables.append(Paragraph(f"{number}.&nbsp;&nbsp;{content}", styles["numbered"]))
                continue

            # Bullet point:  "* item" or "- item"
            bullet_match = re.match(r'^[*\-]\s+(.*)', stripped)
            if bullet_match:
                content = self._md_to_rl(bullet_match.group(1))
                flowables.append(Paragraph(f"•&nbsp;&nbsp;{content}", styles["bullet"]))
                continue

            # Plain text / inline bold headings
            flowables.append(Paragraph(self._md_to_rl(stripped), styles["body"]))

        return flowables

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(self):
        if not self.turns:
            print("\n[Logger] Nothing to save.")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.save_dir, f"chat_{timestamp}.pdf")

        # --- Styles ---
        title_style = ParagraphStyle(
            "title", fontSize=18, textColor=colors.HexColor("#1F3864"),
            spaceAfter=6, fontName="Helvetica-Bold"
        )
        meta_style = ParagraphStyle(
            "meta", fontSize=10, textColor=colors.grey,
            spaceAfter=4, fontName="Helvetica"
        )
        turn_label_style = ParagraphStyle(
            "turn_label", fontSize=11, textColor=colors.HexColor("#2E5FA3"),
            spaceBefore=4, spaceAfter=6, fontName="Helvetica-Bold"
        )
        speaker_label_style = {
            "you": ParagraphStyle(
                "you_label", fontSize=10, textColor=colors.HexColor("#2E5FA3"),
                fontName="Helvetica-Bold", spaceAfter=3
            ),
            "assistant": ParagraphStyle(
                "asst_label", fontSize=10, textColor=colors.HexColor("#1A6B2E"),
                fontName="Helvetica-Bold", spaceAfter=3
            ),
        }
        content_styles = {
            "body": ParagraphStyle(
                "body", fontSize=10, fontName="Helvetica",
                leading=15, spaceAfter=4, leftIndent=12
            ),
            "bullet": ParagraphStyle(
                "bullet", fontSize=10, fontName="Helvetica",
                leading=15, spaceAfter=3, leftIndent=24, firstLineIndent=-12
            ),
            "numbered": ParagraphStyle(
                "numbered", fontSize=10, fontName="Helvetica",
                leading=15, spaceAfter=3, leftIndent=24, firstLineIndent=-12
            ),
        }

        # --- Build story ---
        story = []

        story.append(Paragraph("TomRiddleDiary — Chat History", title_style))
        story.append(Paragraph(f"Date  : {datetime.now().strftime('%B %d, %Y  %H:%M:%S')}", meta_style))
        story.append(Paragraph(f"Model : {self.model_name}", meta_style))
        story.append(Paragraph(f"Turns : {len(self.turns)}", meta_style))
        story.append(Spacer(1, 0.15 * inch))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1F3864")))
        story.append(Spacer(1, 0.15 * inch))

        for i, turn in enumerate(self.turns, start=1):
            story.append(Paragraph(f"Turn {i}", turn_label_style))

            story.append(Paragraph("You", speaker_label_style["you"]))
            story += self._build_paragraphs(turn["query"], content_styles)
            story.append(Spacer(1, 0.08 * inch))

            story.append(Paragraph("Assistant", speaker_label_style["assistant"]))
            story += self._build_paragraphs(turn["response"], content_styles)

            story.append(Spacer(1, 0.1 * inch))
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
            story.append(Spacer(1, 0.12 * inch))

        doc = SimpleDocTemplate(
            filepath, pagesize=letter,
            leftMargin=0.9 * inch, rightMargin=0.9 * inch,
            topMargin=0.9 * inch, bottomMargin=0.9 * inch
        )
        doc.build(story)
        print(f"\n[Logger] Chat saved to: {filepath}")
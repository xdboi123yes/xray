"""Build a clean, A4-readable Figure 1 and MDPI Graphical Abstract for TCR-P.

Canvas is 900 x 520 logical units so every label prints at >= 7.5 pt when
placed at full text width (~15.8 cm) on an MDPI A4 page.

Outputs:
  - paper/figure1_tcrp.pdf       (vector PDF for LaTeX)
  - paper/figure1_tcrp.png       (high-DPI PNG, 2700 x 1560 px)
  - paper/graphical_abstract.png (MDPI Graphical Abstract, 2200 x 1271 px)

Needs the system cairo library (macOS: brew install cairo).
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cairosvg
import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID_PATH = REPO_ROOT / "paper" / "synthetic_quality_grid.png"
OUT_FIG_PDF = REPO_ROOT / "paper" / "figure1_tcrp.pdf"
OUT_FIG_PNG = REPO_ROOT / "paper" / "figure1_tcrp.png"
OUT_GA_PNG = REPO_ROOT / "paper" / "graphical_abstract.png"


def extract_real_xray_and_clahe() -> tuple[str, str]:
    """Crop the first real NIH radiograph from synthetic_quality_grid.png and apply CLAHE."""
    img = Image.open(GRID_PATH).convert("L")
    arr = np.array(img)
    w, _ = img.size

    left_half = arr[:, : w // 2]
    non_white_cols = np.where(left_half.mean(axis=0) < 245)[0]
    x0, x1 = int(non_white_cols[0]), int(non_white_cols[-1])

    row_means = arr[:, x0:x1].mean(axis=1)
    is_img = row_means < 240
    start = None
    first_seg = None
    for i, val in enumerate(is_img):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start > 200:
                first_seg = (start, i)
                break
            start = None
    if first_seg is None:
        raise RuntimeError("Could not locate real radiograph in synthetic_quality_grid.png")

    y0, y1 = first_seg
    raw = arr[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2]

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(raw)

    def to_b64(gray: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(gray).resize((420, 420), Image.Resampling.LANCZOS).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    return to_b64(raw), to_b64(enhanced)


def build_svg(raw_b64: str, clahe_b64: str) -> str:
    """Return a clean, high-legibility 900x520 SVG for A4 print & MDPI Graphical Abstract."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     width="900" height="520" viewBox="0 0 900 520">
  <defs>
    <style>
      .s {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}
      .tag {{ font-size: 10.5px; font-weight: 800; letter-spacing: 0.6px; }}
      .h2 {{ font-size: 15px; font-weight: 700; fill: #0F172A; }}
      .body {{ font-size: 12px; font-weight: 500; fill: #475569; }}
      .bold {{ font-size: 12px; font-weight: 700; fill: #0F172A; }}
      .pill {{ font-size: 11px; font-weight: 700; }}
      .mval {{ font-size: 18px; font-weight: 800; }}
      .mlbl {{ font-size: 11px; font-weight: 700; fill: #334155; }}
    </style>

    <filter id="sh" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2.5" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>

    <clipPath id="clip-raw">
      <rect x="28" y="48" width="132" height="132" rx="8"/>
    </clipPath>
    <clipPath id="clip-clahe">
      <rect x="28" y="246" width="132" height="132" rx="8"/>
    </clipPath>

    <marker id="ar-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#64748B"/>
    </marker>
    <marker id="ar-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0D9488"/>
    </marker>
    <marker id="ar-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#EA580C"/>
    </marker>
    <marker id="ar-indigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#4338CA"/>
    </marker>

    <linearGradient id="conf-grad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#FDBA74"/>
      <stop offset="44%" stop-color="#FB923C"/>
      <stop offset="44%" stop-color="#5EEAD4"/>
      <stop offset="100%" stop-color="#0D9488"/>
    </linearGradient>

    <linearGradient id="dist-grad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#4338CA" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="#4338CA" stop-opacity="0.04"/>
    </linearGradient>
  </defs>

  <!-- White Canvas -->
  <rect x="0" y="0" width="900" height="520" fill="#FFFFFF"/>

  <!-- ==================== COLUMN 1: INPUT & CLAHE ==================== -->
  <g filter="url(#sh)">
    <rect x="14" y="14" width="160" height="414" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>
  <text x="94" y="36" text-anchor="middle" class="s tag" fill="#475569">1. CHEST X-RAY</text>

  <!-- Raw X-ray -->
  <rect x="26" y="46" width="136" height="136" rx="9" fill="#0F172A"/>
  <image x="28" y="48" width="132" height="132" clip-path="url(#clip-raw)" preserveAspectRatio="xMidYMid slice"
         xlink:href="data:image/png;base64,{raw_b64}"/>
  <rect x="33" y="53" width="42" height="18" rx="4" fill="#0F172A" fill-opacity="0.78"/>
  <text x="54" y="65.5" text-anchor="middle" class="s" font-size="9.5" font-weight="700" fill="#FFFFFF">RAW</text>

  <!-- CLAHE Arrow + Pill -->
  <line x1="94" y1="184" x2="94" y2="195" stroke="#0D9488" stroke-width="2.2"/>
  <rect x="24" y="196" width="140" height="28" rx="14" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.2"/>
  <text x="94" y="214" text-anchor="middle" class="s pill" fill="#0F766E">CLAHE · 224×224</text>
  <line x1="94" y1="224" x2="94" y2="238" stroke="#0D9488" stroke-width="2.2" marker-end="url(#ar-teal)"/>

  <!-- CLAHE X-ray -->
  <rect x="26" y="244" width="136" height="136" rx="9" fill="#0F172A" stroke="#0D9488" stroke-width="2"/>
  <image x="28" y="246" width="132" height="132" clip-path="url(#clip-clahe)" preserveAspectRatio="xMidYMid slice"
         xlink:href="data:image/png;base64,{clahe_b64}"/>
  <rect x="33" y="251" width="54" height="18" rx="4" fill="#0D9488" fill-opacity="0.92"/>
  <text x="60" y="263.5" text-anchor="middle" class="s" font-size="9.5" font-weight="700" fill="#FFFFFF">CLAHE</text>

  <text x="94" y="402" text-anchor="middle" class="s bold">Preprocessed Input</text>
  <text x="94" y="418" text-anchor="middle" class="s body">NIH ChestX-Ray14</text>

  <!-- Arrow: Col 1 -> Col 2 -->
  <path d="M 174 312 L 188 312 Q 194 312 194 306 L 194 98 Q 194 92 200 92 L 208 92"
        fill="none" stroke="#64748B" stroke-width="2.2" marker-end="url(#ar-slate)"/>

  <!-- ==================== COLUMN 2: TIER 1 + GATE ==================== -->
  <!-- Card 2A: Tier 1 MobileNetV2 -->
  <g filter="url(#sh)">
    <rect x="216" y="14" width="194" height="164" rx="12" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.8"/>
  </g>
  <text x="230" y="36" class="s tag" fill="#0F766E">2. TIER 1 SCREENING</text>

  <!-- Compact CNN Icon -->
  <g transform="translate(230, 50)">
    <rect x="0" y="4" width="10" height="36" rx="2" fill="#99F6E4" stroke="#0D9488" stroke-width="1.3"/>
    <rect x="14" y="9" width="10" height="26" rx="2" fill="#5EEAD4" stroke="#0D9488" stroke-width="1.3"/>
    <rect x="28" y="14" width="10" height="16" rx="2" fill="#0D9488"/>
  </g>
  <text x="280" y="68" class="s h2">MobileNetV2</text>
  <text x="280" y="86" class="s body">2.88M · 0.60 GFLOPs</text>

  <rect x="230" y="106" width="166" height="56" rx="8" fill="#FFFFFF" stroke="#99F6E4" stroke-width="1.3"/>
  <text x="313" y="129" text-anchor="middle" class="s bold">Confidence Score</text>
  <text x="313" y="149" text-anchor="middle" class="s" font-size="13" font-weight="700" fill="#0F766E">c₁(x) = max p₁(x)</text>

  <!-- Arrow: Tier 1 -> Gate -->
  <line x1="313" y1="178" x2="313" y2="205" stroke="#EA580C" stroke-width="2.4" marker-end="url(#ar-orange)"/>

  <!-- Card 2B: Adaptive Routing Gate -->
  <g filter="url(#sh)">
    <rect x="216" y="214" width="194" height="214" rx="12" fill="#FFF7ED" stroke="#EA580C" stroke-width="1.8"/>
  </g>
  <text x="230" y="236" class="s tag" fill="#C2410C">ADAPTIVE GATE</text>

  <text x="242" y="264" class="s h2" fill="#9A3412">c₁(x) ≥ τ<tspan font-size="10.5" font-style="italic" dy="3">t</tspan><tspan dy="-3"> ?</tspan></text>
  <text x="313" y="284" text-anchor="middle" class="s body">Sliding window W</text>

  <!-- Visual Confidence Bar -->
  <rect x="232" y="318" width="162" height="22" rx="11" fill="url(#conf-grad)" stroke="#CBD5E1" stroke-width="1"/>
  <line x1="303" y1="308" x2="303" y2="348" stroke="#0F172A" stroke-width="2.4" stroke-dasharray="3,2"/>
  <rect x="287" y="293" width="32" height="19" rx="4" fill="#0F172A"/>
  <text x="300" y="306.5" text-anchor="middle" class="s" font-size="11.5" font-weight="700" fill="#FFFFFF">τ</text>
  <text x="307" y="309" text-anchor="middle" class="s" font-size="8.5" font-weight="700" font-style="italic" fill="#FFFFFF">t</text>

  <!-- Split Pills -->
  <rect x="228" y="360" width="80" height="54" rx="8" fill="#FFFFFF" stroke="#FDBA74" stroke-width="1.3"/>
  <text x="268" y="383" text-anchor="middle" class="s" font-size="15.5" font-weight="800" fill="#EA580C">43.9%</text>
  <text x="268" y="402" text-anchor="middle" class="s" font-size="11" font-weight="600" fill="#9A3412">Escalate</text>

  <rect x="318" y="360" width="80" height="54" rx="8" fill="#FFFFFF" stroke="#5EEAD4" stroke-width="1.3"/>
  <text x="358" y="383" text-anchor="middle" class="s" font-size="15.5" font-weight="800" fill="#0D9488">56.1%</text>
  <text x="358" y="402" text-anchor="middle" class="s" font-size="11" font-weight="600" fill="#0F766E">Fast Exit</text>

  <!-- ==================== ROUTING ARROWS ==================== -->
  <!-- Fast Exit Arrow (Teal) -> Upper Express Track -->
  <path d="M 410 256 L 424 256 Q 430 256 430 250 L 430 70 Q 430 64 436 64 L 448 64"
        fill="none" stroke="#0D9488" stroke-width="2.6" marker-end="url(#ar-teal)"/>

  <!-- Escalate Arrow (Orange) -> Tier 2 -->
  <line x1="410" y1="330" x2="448" y2="330" stroke="#EA580C" stroke-width="2.6" marker-end="url(#ar-orange)"/>

  <!-- ==================== COLUMN 3: FAST EXIT & TIER 2 ==================== -->
  <!-- Express Fast Exit Card -->
  <g filter="url(#sh)">
    <rect x="456" y="14" width="256" height="96" rx="12" fill="#ECFDF5" stroke="#0D9488" stroke-width="1.8" stroke-dasharray="6,3"/>
  </g>
  <rect x="470" y="28" width="126" height="24" rx="12" fill="#0D9488"/>
  <text x="533" y="44" text-anchor="middle" class="s pill" fill="#FFFFFF">FAST EXIT · 56.1%</text>

  <text x="470" y="75" class="s h2" fill="#065F46">Direct Tier-1 Output</text>
  <text x="470" y="95" class="s body" fill="#0F766E">Bypasses Tier 2 (−56% MC/TTA)</text>

  <!-- Arrow: Fast Exit -> Automated Output -->
  <line x1="712" y1="64" x2="736" y2="64" stroke="#0D9488" stroke-width="2.6" marker-end="url(#ar-teal)"/>

  <!-- Tier 2 Deep Analysis Card -->
  <g filter="url(#sh)">
    <rect x="456" y="128" width="256" height="300" rx="12" fill="#EEF2FF" stroke="#4338CA" stroke-width="1.8"/>
  </g>
  <rect x="470" y="142" width="128" height="24" rx="12" fill="#EA580C"/>
  <text x="534" y="158" text-anchor="middle" class="s pill" fill="#FFFFFF">ESCALATE · 43.9%</text>
  <text x="606" y="158" class="s tag" fill="#3730A3">3. TIER 2</text>

  <!-- Single Backbone Selector (Mutually Exclusive) -->
  <text x="470" y="185" class="s" font-size="11" font-weight="700" fill="#312E81">One Backbone (never combined):</text>

  <rect x="470" y="194" width="102" height="52" rx="8" fill="#FFFFFF" stroke="#A5B4FC" stroke-width="1.4"/>
  <text x="521" y="216" text-anchor="middle" class="s bold" fill="#1E1B4B">EffNet-B4</text>
  <text x="521" y="234" text-anchor="middle" class="s" font-size="10.5" font-weight="500" fill="#64748B">3.01 GFLOPs</text>

  <circle cx="584" cy="220" r="11" fill="#4338CA"/>
  <text x="584" y="223.5" text-anchor="middle" class="s" font-size="8.5" font-weight="800" fill="#FFFFFF">OR</text>

  <rect x="596" y="194" width="102" height="52" rx="8" fill="#FFFFFF" stroke="#4338CA" stroke-width="2"/>
  <text x="647" y="216" text-anchor="middle" class="s bold" fill="#312E81">Swin-B</text>
  <text x="647" y="234" text-anchor="middle" class="s" font-size="10.5" font-weight="600" fill="#4338CA">30.86 GFLOPs</text>

  <!-- MC Dropout x TTA + Mini Bell Curve -->
  <rect x="470" y="258" width="228" height="76" rx="8" fill="#FFFFFF" stroke="#C7D2FE" stroke-width="1.3"/>
  <text x="482" y="279" class="s bold" fill="#1E1B4B">MC (20) × TTA (10)</text>
  <text x="482" y="299" class="s body">Predictive uncertainty</text>
  <text x="482" y="319" class="s" font-size="12" font-weight="700" fill="#4338CA">Mean μ₂ · Var σ²</text>

  <!-- Mini Gaussian Plot -->
  <g transform="translate(612, 267)">
    <rect x="0" y="0" width="76" height="58" rx="6" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>
    <line x1="7" y1="43" x2="69" y2="43" stroke="#94A3B8" stroke-width="1"/>
    <path d="M 9 43 C 19 43, 24 11, 38 11 C 52 11, 57 43, 67 43 Z" fill="url(#dist-grad)"/>
    <path d="M 9 43 C 19 43, 24 11, 38 11 C 52 11, 57 43, 67 43" fill="none" stroke="#4338CA" stroke-width="2"/>
    <line x1="38" y1="11" x2="38" y2="43" stroke="#EA580C" stroke-width="1.5" stroke-dasharray="2.5,2"/>
    <text x="38" y="54" text-anchor="middle" class="s" font-size="9" font-weight="700" fill="#3730A3">μ₂ ± σ</text>
  </g>

  <!-- Calibration & Conformal Box -->
  <rect x="470" y="346" width="228" height="68" rx="8" fill="#FFFFFF" stroke="#C7D2FE" stroke-width="1.3"/>
  <text x="482" y="369" class="s bold" fill="#1E1B4B">Temp. Scaling (T<tspan font-size="8.5" dy="2">cal</tspan><tspan dy="-2">) + Conformal</tspan></text>
  <rect x="482" y="381" width="114" height="23" rx="5" fill="#ECFDF5" stroke="#A7F3D0" stroke-width="1"/>
  <text x="489" y="396.5" class="s" font-size="10.5" font-weight="700" fill="#047857">ECE 0.061</text>
  <line x1="544" y1="393" x2="554" y2="393" stroke="#047857" stroke-width="1.4"/>
  <polyline points="551,390.2 554.5,393 551,395.8" fill="none" stroke="#047857" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="558" y="396.5" class="s" font-size="10.5" font-weight="700" fill="#047857">0.037</text>

  <rect x="602" y="381" width="86" height="23" rx="5" fill="#EEF2FF" stroke="#C7D2FE" stroke-width="1"/>
  <text x="645" y="396.5" text-anchor="middle" class="s" font-size="10.5" font-weight="700" fill="#3730A3">Set C(x)</text>

  <!-- Arrows: Tier 2 -> Col 4 -->
  <path d="M 712 248 L 722 248 Q 727 248 727 243 L 727 166 Q 727 161 732 161 L 736 161"
        fill="none" stroke="#4338CA" stroke-width="2.4" marker-end="url(#ar-indigo)"/>
  <line x1="712" y1="358" x2="736" y2="358" stroke="#EA580C" stroke-width="2.4" marker-end="url(#ar-orange)"/>

  <!-- ==================== COLUMN 4: CLINICAL OUTPUTS ==================== -->
  <!-- 4A: Automated Decision -->
  <g filter="url(#sh)">
    <rect x="744" y="14" width="142" height="202" rx="12" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.8"/>
  </g>
  <rect x="744" y="14" width="142" height="32" rx="12" fill="#0D9488"/>
  <rect x="744" y="32" width="142" height="14" fill="#0D9488"/>
  <text x="815" y="35" text-anchor="middle" class="s tag" fill="#FFFFFF">4A. AUTO TRIAGE</text>

  <!-- Check icon -->
  <circle cx="815" cy="74" r="16" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.6"/>
  <path d="M 808 74 L 813 79 L 823 68" fill="none" stroke="#0F766E" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>

  <text x="815" y="112" text-anchor="middle" class="s bold">Singleton Set</text>
  <rect x="758" y="124" width="114" height="28" rx="14" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.3"/>
  <text x="815" y="142" text-anchor="middle" class="s pill" fill="#0F766E">{{No Finding}}</text>

  <rect x="758" y="160" width="114" height="28" rx="14" fill="#EEF2FF" stroke="#4338CA" stroke-width="1.3"/>
  <text x="815" y="178" text-anchor="middle" class="s pill" fill="#3730A3">{{Pneumothorax}}</text>

  <text x="815" y="206" text-anchor="middle" class="s" font-size="10.5" font-weight="600" fill="#64748B">ŷ, p, σ², C(x)</text>

  <!-- 4B: Human Deferral -->
  <g filter="url(#sh)">
    <rect x="744" y="234" width="142" height="194" rx="12" fill="#FFF7ED" stroke="#EA580C" stroke-width="1.8"/>
  </g>
  <rect x="744" y="234" width="142" height="32" rx="12" fill="#EA580C"/>
  <rect x="744" y="252" width="142" height="14" fill="#EA580C"/>
  <text x="815" y="255" text-anchor="middle" class="s tag" fill="#FFFFFF">4B. DEFERRAL</text>

  <!-- Radiologist Vector Icon -->
  <g transform="translate(793, 278)">
    <circle cx="22" cy="22" r="22" fill="#FFEDD5" stroke="#EA580C" stroke-width="1.6"/>
    <circle cx="22" cy="14.5" r="6" fill="#C2410C"/>
    <path d="M 10.5 34 C 10.5 25.5, 33.5 25.5, 33.5 34" fill="#C2410C"/>
    <path d="M 17.5 25 L 22 31.5 L 26.5 25" fill="none" stroke="#FFF7ED" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="36" cy="35" r="7" fill="#FFFFFF" stroke="#EA580C" stroke-width="1.3"/>
    <line x1="36" y1="31.5" x2="36" y2="38.5" stroke="#EA580C" stroke-width="2" stroke-linecap="round"/>
    <line x1="32.5" y1="35" x2="39.5" y2="35" stroke="#EA580C" stroke-width="2" stroke-linecap="round"/>
  </g>

  <text x="815" y="346" text-anchor="middle" class="s h2" fill="#9A3412">Radiologist</text>
  <text x="815" y="364" text-anchor="middle" class="s body" fill="#9A3412">Expert Review</text>

  <rect x="756" y="378" width="118" height="34" rx="7" fill="#FFFFFF" stroke="#FDBA74" stroke-width="1.3"/>
  <text x="815" y="394" text-anchor="middle" class="s pill" fill="#C2410C">C(x) = {{0, 1}}</text>
  <text x="815" y="407" text-anchor="middle" class="s" font-size="9.5" font-weight="600" fill="#9A3412">or high σ²(x)</text>

  <!-- ==================== BOTTOM METRICS BAR (COMPACT) ==================== -->
  <g filter="url(#sh)">
    <rect x="14" y="446" width="872" height="60" rx="10" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
  </g>

  <!-- M1 -->
  <rect x="28" y="457" width="5" height="38" rx="2.5" fill="#4338CA"/>
  <text x="42" y="476" class="s mval" fill="#3730A3">0.926</text>
  <text x="42" y="493" class="s mlbl">AUC-ROC (Swin-B A13)</text>

  <line x1="234" y1="458" x2="234" y2="494" stroke="#E2E8F0" stroke-width="1.3"/>

  <!-- M2 -->
  <rect x="250" y="457" width="5" height="38" rx="2.5" fill="#0D9488"/>
  <text x="264" y="476" class="s mval" fill="#0F766E">−56%</text>
  <text x="264" y="493" class="s mlbl">MC/TTA Cost (NVIDIA L4)</text>

  <line x1="454" y1="458" x2="454" y2="494" stroke="#E2E8F0" stroke-width="1.3"/>

  <!-- M3 -->
  <rect x="470" y="457" width="5" height="38" rx="2.5" fill="#059669"/>
  <text x="484" y="476" class="s mval" fill="#047857">0.037</text>
  <text x="484" y="493" class="s mlbl">15-Bin ECE (from 0.061)</text>

  <line x1="670" y1="458" x2="670" y2="494" stroke="#E2E8F0" stroke-width="1.3"/>

  <!-- M4 -->
  <rect x="686" y="457" width="5" height="38" rx="2.5" fill="#EA580C"/>
  <text x="700" y="476" class="s mval" fill="#C2410C">95.0–97.5%</text>
  <text x="700" y="493" class="s mlbl">Conformal Coverage (95%)</text>
</svg>
"""


def main() -> None:
    raw_b64, clahe_b64 = extract_real_xray_and_clahe()
    svg_text = build_svg(raw_b64, clahe_b64)
    svg_bytes = svg_text.encode("utf-8")

    cairosvg.svg2pdf(bytestring=svg_bytes, write_to=str(OUT_FIG_PDF))
    cairosvg.svg2png(bytestring=svg_bytes, write_to=str(OUT_FIG_PNG), output_width=2700)
    cairosvg.svg2png(bytestring=svg_bytes, write_to=str(OUT_GA_PNG), output_width=2200)

    print(f"Wrote {OUT_FIG_PDF.relative_to(REPO_ROOT)} ({OUT_FIG_PDF.stat().st_size:,} bytes)")
    print(f"Wrote {OUT_FIG_PNG.relative_to(REPO_ROOT)} ({OUT_FIG_PNG.stat().st_size:,} bytes)")
    print(f"Wrote {OUT_GA_PNG.relative_to(REPO_ROOT)} ({OUT_GA_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

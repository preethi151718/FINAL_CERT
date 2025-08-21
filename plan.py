import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="DO-178C ML Planning Compliance Dashboard",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# DO-178C PLANNING PHASE WEIGHT (from the certification document)
PHASE_WEIGHT = 8.0  # 8% of total certification score

# PLANNING CHECKLIST ITEM WEIGHTS (from certification document)
PLANNING_WEIGHTS = {
    "Certification Basis & Objectives": 1.5,
    "Initial Safety & AI Risk Review": 2.0,
    "ML Lifecycle Planning": 1.5,
    "Roles, Responsibilities & Training": 1.0,
    "Standards Adapted for ML": 1.0,
    "Data Management Strategy": 0.5,
    "Tools & Third Party ML Policy": 0.5
}

# Custom CSS - matching dev.py style
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff6b6b;
        margin: 0.5rem 0;
    }
    .test-passed {
        border-left-color: #51cf66;
    }
    .test-warning {
        border-left-color: #ffd43b;
    }
    .test-failed {
        border-left-color: #ff6b6b;
    }
    .expandable-section {
        border: 1px solid #ddd;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        padding: 1rem;
    }
    .checklist-item {
        padding: 0.8rem;
        margin: 0.3rem 0;
        border-radius: 0.4rem;
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
    }
    .score-badge {
        display: inline-block;
        padding: 0.2rem 0.8rem;
        border-radius: 1rem;
        font-weight: bold;
        font-size: 0.85rem;
    }
    .score-excellent { background-color: #d4edda; color: #155724; }
    .score-good { background-color: #d1ecf1; color: #0c5460; }
    .score-fair { background-color: #fff3cd; color: #856404; }
    .score-poor { background-color: #f8d7da; color: #721c24; }
    .weight-info {
        font-size: 0.8rem;
        color: #666;
        font-style: italic;
    }
    .manual-score-container {
        background-color: #f8f9fa;
        padding: 8px;
        border-radius: 4px;
        border-left: 4px solid #007bff;
        margin: 4px 0;
    }
    .high-priority {
        border-left: 4px solid #ffc107;
        background-color: #fff8e1;
    }
</style>
""", unsafe_allow_html=True)

# Global variables to store manual scores - Initialize to empty
if 'planning_manual_scores' not in st.session_state:
    st.session_state.planning_manual_scores = {}

# Planning Checklist Items with detailed descriptions
PLANNING_CHECKLIST_ITEMS = {
    "Certification Basis & Objectives": {
        "description": "Establish certification basis, define compliance objectives, and identify applicable standards for ML systems",
        "guidance": "Assess certification authority engagement, regulatory requirements analysis, DO-178C objective mapping for ML, compliance strategy definition, and certification plan completeness. Verify clear understanding of certification requirements and objectives alignment with ML system characteristics."
    },
    "Initial Safety & AI Risk Review": {
        "description": "Conduct comprehensive safety assessment and AI-specific risk analysis for ML system integration",
        "guidance": "Evaluate safety assessment methodology, AI risk identification processes, failure mode analysis, hazard analysis completeness, risk mitigation strategies, and safety case development. Assess ML-specific risks like algorithmic bias, adversarial inputs, distributional shift, and model degradation."
    },
    "ML Lifecycle Planning": {
        "description": "Define comprehensive ML development lifecycle processes, phases, and activities",
        "guidance": "Review lifecycle model definition, phase gate criteria, activity sequencing, milestone planning, iterative development support, and lifecycle process integration with traditional software development. Assess data-centric development considerations and model evolution planning."
    },
    "Roles, Responsibilities & Training": {
        "description": "Define team structure, roles, responsibilities, and competency requirements for ML system development",
        "guidance": "Evaluate organizational structure, role definitions, responsibility matrices, competency frameworks, training programs, certification requirements, and skill gap analysis. Assess ML-specific roles like data scientists, ML engineers, and AI safety specialists."
    },
    "Standards Adapted for ML": {
        "description": "Adapt and extend DO-178C standards and practices for ML system development and certification",
        "guidance": "Review standard adaptation methodology, ML-specific extensions, process modifications, objective interpretations, guidance material development, and compliance demonstration approaches. Assess how traditional verification activities are modified for ML components."
    },
    "Data Management Strategy": {
        "description": "Establish comprehensive strategy for ML data lifecycle management, quality, and governance",
        "guidance": "Evaluate data governance framework, data quality standards, data collection procedures, annotation guidelines, data versioning strategies, privacy protection measures, and data bias mitigation approaches. Assess data lineage tracking and data validation procedures."
    },
    "Tools & Third Party ML Policy": {
        "description": "Define policies and procedures for ML tools, frameworks, libraries, and third-party component usage",
        "guidance": "Review tool evaluation criteria, qualification procedures, third-party risk assessment, license compliance, security evaluation, tool validation requirements, and vendor management processes. Assess ML framework selection, model repositories, and pre-trained model usage policies."
    }
}

def get_weighted_score_badge(score, weight):
    """Show only the raw score out of 5, no percent or weight - MATCHING dev.py"""
    if score >= 4.5:
        badge_class = "score-excellent"
        icon = "✅"
    elif score >= 3.5:
        badge_class = "score-good"
        icon = "✅"
    elif score >= 2.5:
        badge_class = "score-fair"
        icon = "⚠️"
    else:
        badge_class = "score-poor"
        icon = "❌"
    return f'<span class="score-badge {badge_class}">{icon} {score:.1f}/5</span>'

def calculate_weighted_planning_score():
    """Calculate weighted Planning score - MATCHING dev.py methodology"""
    total_weighted_score = 0
    total_possible_weighted = 0
    
    for item_name, weight in PLANNING_WEIGHTS.items():
        # Get score, default to 0.0 if not set
        score = st.session_state.planning_manual_scores.get(item_name, 0.0)
        
        # Calculate weighted contribution (score * weight)
        weighted_contribution = (score / 5.0) * weight
        total_weighted_score += weighted_contribution
        total_possible_weighted += weight
    
    # Calculate phase percentage achievement
    phase_achievement_percent = (total_weighted_score / total_possible_weighted * 100) if total_possible_weighted > 0 else 0
    
    # Calculate contribution to overall certification
    overall_contribution = (phase_achievement_percent / 100) * PHASE_WEIGHT
    
    return phase_achievement_percent, overall_contribution

def render_weighted_planning_item(item_name, item_info):
    """Render individual Planning item with weighted scoring - MATCHING dev.py style"""
    weight = PLANNING_WEIGHTS[item_name]
    score = st.session_state.planning_manual_scores.get(item_name, 0.0)  # Default to 0.0
    
    # Create container with custom styling
    with st.container():
        col1, col2, col3 = st.columns([6, 2, 1])
        
        with col1:
            # Simple display without percentages - MATCHING dev.py
            st.write(f"**📝 {item_name}** (Manual)")
        
        with col2:
            st.markdown(get_weighted_score_badge(score, weight), unsafe_allow_html=True)
        
        with col3:
            expand_key = f"expand_planning_{item_name}"
            if st.button("🔍", key=expand_key, help="View details"):
                st.session_state[f"show_details_{expand_key}"] = not st.session_state.get(f"show_details_{expand_key}", False)
        
        # Show manual scoring interface directly (always visible) - MATCHING dev.py
        key = f"planning_manual_score_{item_name}"
        
        col_label, col_slider = st.columns([2, 4])
        with col_label:
            st.write("**Enter Score:**")
        with col_slider:
            manual_score = st.slider(
                f"Score for {item_name}",
                min_value=0.0,  # Allow 0.0 as minimum
                max_value=5.0,
                value=score,  # Use current score
                step=0.5,
                key=key,
                label_visibility="collapsed"  # Hide redundant label
            )
            # Update session state
            st.session_state.planning_manual_scores[item_name] = manual_score
        
        # Show details if expanded
        if st.session_state.get(f"show_details_{expand_key}", False):
            st.info("ℹ️ This item requires manual assessment. Please rate based on your Planning compliance evaluation using the slider above.")
            
            with st.expander("📋 Detailed Assessment Guidance", expanded=False):
                st.write(f"**Description:** {item_info['description']}")
                st.write(f"**Assessment Guidance:** {item_info['guidance']}")
                
                # Scoring criteria
                st.write("**Scoring Criteria:**")
                st.write("- **5.0**: Excellent - Exceeds requirements, comprehensive ML planning, best practices implemented")
                st.write("- **4.0**: Good - Meets requirements well, thorough planning, good ML adaptations")
                st.write("- **3.0**: Satisfactory - Meets basic requirements, adequate planning, some ML considerations")
                st.write("- **2.0**: Poor - Below requirements, incomplete planning, limited ML considerations")
                st.write("- **1.0**: Failed - Does not meet requirements, inadequate planning, ML aspects missing")
                st.write("- **0.0**: Not Completed - Item not started, assessed, or not applicable")

def generate_weighted_planning_report():
    """Generate summary report - MATCHING dev.py style with 1 row summary table"""
    phase_achievement, overall_contribution = calculate_weighted_planning_score()
    
    report_content = f"""
# DO-178C ML Planning Phase Compliance Report (Summary)
**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

| Phase     | Phase Achievement (%) | Phase Weight | Weighted Score |
|:----------|---------------------:|------------:|--------------:|
| Planning  | {phase_achievement:.2f} | {PHASE_WEIGHT / 100:.2f} | {overall_contribution:.2f} |

**Total Weighted Planning Score:** {overall_contribution:.2f} / {PHASE_WEIGHT}

"""
    return report_content

def main():
    st.title("📋 DO-178C ML Planning Phase Dashboard")
    st.markdown("**ResNet50 Vehicle Classification Model - Planning Phase**")
    st.markdown(f"*Planning Phase Weight: {PHASE_WEIGHT}% of Total Certification*")
    
    # ENHANCED: Add initialization button and status - MATCHING dev.py
    st.sidebar.header("🚀 Quick Start")
    
    # Initialize all manual scores to 0.0 button
    if st.sidebar.button("🔄 Reset All Planning Scores to Zero"):
        for item_name in PLANNING_WEIGHTS.keys():
            key = f"planning_manual_score_{item_name}"
            st.session_state.planning_manual_scores[item_name] = 0.0
        st.sidebar.success("✅ All Planning scores reset to 0.0")
    
    # Show manual items count
    total_items = len(PLANNING_WEIGHTS)
    st.sidebar.info(f"📝 {total_items} manual Planning items require your input")
    
    # Overview Dashboard - MATCHING dev.py SIMPLIFIED STYLE
    st.header("📊 Planning Compliance Overview")
    
    # Calculate weighted scores
    phase_achievement, overall_contribution = calculate_weighted_planning_score()
    
    # Main content - Planning Checklist Items - REMOVED COMPLEX HEADER
    st.header("📋 Planning Checklist")
    st.info("💡 All Planning items are manual assessment. Scoring sliders are directly visible for easy entry.")
    
    for item_name, item_info in PLANNING_CHECKLIST_ITEMS.items():
        render_weighted_planning_item(item_name, item_info)
        st.markdown("---")
    
    # Generate Report - MATCHING dev.py SIMPLE BUTTON
    if st.button("📄 Generate Planning Compliance Report"):
        if any(score > 0 for score in st.session_state.planning_manual_scores.values()):
            report_content = generate_weighted_planning_report()
            
            # Display report
            st.markdown(report_content)
            
            # Download button
            st.download_button(
                label="📥 Download Planning Report",
                data=report_content,
                file_name=f"planning_compliance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown"
            )
        else:
            st.warning("Please complete at least one Planning assessment before generating report.")
    
    # Help section - UPDATED with new manual scoring info MATCHING dev.py
    with st.expander("ℹ️ Help & Documentation"):
        st.markdown(f"""
        ## How to Use This Planning Dashboard
        
        ### 1. Getting Started
        - **All scores start at 0.0** for a clean baseline
        - **All Planning items** are manual assessment with direct scoring sliders
        - Use the "Reset All Planning Scores to Zero" button to restart
        - All {len(PLANNING_WEIGHTS)} items require your manual evaluation
        
        ### 2. Manual Entry Process
        - **All items** show scoring sliders immediately for easy entry
        - Score from 0.0 (not completed) to 5.0 (excellent)
        - Click 🔍 to expand detailed guidance for each item
        
        ### 3. Planning Scoring System (0.0 - 5.0 scale)
        
        **For all manual entry items (📝), use these guidelines:**
        
        - **5.0**: **Excellent** - Fully exceeds Planning requirements, exceptional compliance
        - **4.5**: **Very Good** - Exceeds most Planning requirements with minor gaps
        - **4.0**: **Good** - Meets all Planning requirements well, solid compliance
        - **3.5**: **Above Average** - Meets Planning requirements with room for improvement
        - **3.0**: **Satisfactory** - Meets basic Planning requirements, acceptable baseline
        - **2.5**: **Below Average** - Partially meets Planning requirements, some concerns
        - **2.0**: **Poor** - Minimal Planning compliance, significant gaps
        - **1.5**: **Very Poor** - Major Planning gaps, substantial non-compliance
        - **1.0**: **Failed** - Does not meet Planning requirements, critical issues
        - **0.5**: **Critical Failure** - Significant non-compliance, major risks
        - **0.0**: **Not Completed** - Item not started, assessed, or not applicable
        
        **Tips for Manual Scoring:**
        - Be honest and objective in your assessments
        - Consider DO-178C Planning requirements and ML-specific needs
        - Document rationale for scores in your project records
        - When in doubt, score conservatively and improve iteratively
        
        ### Item Types
        - **📝 Manual Entry**: Requires your assessment and scoring
        
        ### Planning Phase Weight: {PHASE_WEIGHT}%
        - **Planning Phase** (this dashboard): {PHASE_WEIGHT}%
        - **Development Phases**: 40%
        - **V&V Phases**: 35%
        - **Supporting Phases**: 17%
        
        ### Scoring Methodology
        1. **Item Weights**: Each checklist item has a specific weight within Planning phase
        2. **Phase Contribution**: (Item Score / 5) × Item Weight = Contribution to Planning
        3. **Overall Contribution**: (Phase Achievement %) × Phase Weight = Certification %
        4. **Planning Score**: Sum of all item contributions = X% out of {PHASE_WEIGHT}%
        
        ### Certification Context
        - **Total DO-178C Certification**: 100%
        - **Planning Phase**: {PHASE_WEIGHT}% (this dashboard)
        - **Development Phases**: 40% (separate assessment)
        - **V&V Phases**: 35% (separate assessment)
        - **Supporting Phases**: 17% (separate assessment)
        
        ### Target Scores
        - **Safety-Critical Systems**: Minimum 95% overall certification
        - **Planning Phase Target**: ~{PHASE_WEIGHT * 0.95:.1f}% out of {PHASE_WEIGHT}% ({95:.0f}% of Planning phase)
        """)

if __name__ == "__main__":
    main()
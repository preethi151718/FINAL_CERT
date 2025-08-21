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
    page_title="DO-178C ML QA Compliance Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# DO-178C QA PHASE WEIGHT (from the certification document)
PHASE_WEIGHT = 9.0  # 9% of total certification score

# QA CHECKLIST ITEM WEIGHTS (from certification document)
QA_WEIGHTS = {
    "QA Plan": 1.5,
    "Process Audit": 1.5,
    "Metrics & KPIs (Key Performance Indicators)": 1.0,
    "Defect Prevention": 1.5,
    "Configuration Audits": 1.0,
    "Documentation Review": 1.0,
    "Tool Qualification Verification": 0.5,
    "Training": 0.5,
    "Continuous Improvement": 0.5
}

# Custom CSS - matching plan.py style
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
if 'qa_manual_scores' not in st.session_state:
    st.session_state.qa_manual_scores = {}

# QA Checklist Items with detailed descriptions
QA_CHECKLIST_ITEMS = {
    "QA Plan": {
        "description": "Quality Assurance plan documentation with scope, responsibilities, and schedule",
        "guidance": "Assess QA plan completeness including ML activities coverage (data, model, tests, tools), clear responsibilities, adequate scheduling, resource allocation, and DO-178C compliance. Verify all ML-specific quality aspects are addressed."
    },
    "Process Audit": {
        "description": "Regular audits verifying adherence to SDP, V&V Plan, and CM Plan",
        "guidance": "Evaluate audit scheduling, process compliance verification, audit execution quality, finding documentation, corrective action tracking, and audit effectiveness. Assess both periodic and triggered audits for all development processes."
    },
    "Metrics & KPIs (Key Performance Indicators)": {
        "description": "Metric dashboards for accuracy, latency, defect rate tracking",
        "guidance": "Review key performance and quality metrics tracking over time, dashboard effectiveness, metric relevance to ML systems, automated collection capabilities, trend analysis, and actionable insights generation."
    },
    "Defect Prevention": {
        "description": "Root-cause analysis and prevention measures for defects",
        "guidance": "Assess root-cause analysis completeness for high and medium severity defects, prevention strategy effectiveness, corrective action implementation, defect trend analysis, and prevention measure validation."
    },
    "Configuration Audits": {
        "description": "QA verification that correct model/data versions are used in tests and builds",
        "guidance": "Evaluate QA audit scripts, configuration verification processes, model/data version control verification, build integrity checks, and automated configuration validation capabilities."
    },
    "Documentation Review": {
        "description": "Review and approval of all QA artifacts, plans, reports, and trace matrices",
        "guidance": "Assess documentation review procedures, completeness verification, accuracy validation, consistency checking, approval workflows, and review effectiveness for all QA deliverables."
    },
    "Tool Qualification Verification": {
        "description": "Qualification status verification for QA tools impacting safety or quality",
        "guidance": "Review tool qualification procedures per DO-178C Annex B, qualification evidence completeness, tool usage compliance verification, qualification maintenance, and qualification status reporting."
    },
    "Training": {
        "description": "QA personnel training in ML processes and DO-178C requirements",
        "guidance": "Evaluate training program comprehensiveness, up-to-date ML process knowledge, DO-178C requirements understanding, competency assessment, refresher training records, and continuous learning support."
    },
    "Continuous Improvement": {
        "description": "Lessons learned capture and process updates after each release",
        "guidance": "Assess lessons learned documentation, process improvement implementation, effectiveness measurement, change management, and continuous evolution of QA processes based on project experience."
    }
}

def get_weighted_score_badge(score, weight):
    """Show only the raw score out of 5, no percent or weight - MATCHING plan.py"""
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

def calculate_weighted_qa_score():
    """Calculate weighted QA score - MATCHING plan.py methodology"""
    total_weighted_score = 0
    total_possible_weighted = 0
    
    for item_name, weight in QA_WEIGHTS.items():
        # Get score, default to 0.0 if not set
        score = st.session_state.qa_manual_scores.get(item_name, 0.0)
        
        # Calculate weighted contribution (score * weight)
        weighted_contribution = (score / 5.0) * weight
        total_weighted_score += weighted_contribution
        total_possible_weighted += weight
    
    # Calculate phase percentage achievement
    phase_achievement_percent = (total_weighted_score / total_possible_weighted * 100) if total_possible_weighted > 0 else 0
    
    # Calculate contribution to overall certification
    overall_contribution = (phase_achievement_percent / 100) * PHASE_WEIGHT
    
    return phase_achievement_percent, overall_contribution

def render_weighted_qa_item(item_name, item_info):
    """Render individual QA item with weighted scoring - MATCHING plan.py style"""
    weight = QA_WEIGHTS[item_name]
    score = st.session_state.qa_manual_scores.get(item_name, 0.0)  # Default to 0.0
    
    # Create container with custom styling
    with st.container():
        col1, col2, col3 = st.columns([6, 2, 1])
        
        with col1:
            # Simple display without percentages - MATCHING plan.py
            st.write(f"**📝 {item_name}** (Manual)")
        
        with col2:
            st.markdown(get_weighted_score_badge(score, weight), unsafe_allow_html=True)
        
        with col3:
            expand_key = f"expand_qa_{item_name}"
            if st.button("🔍", key=expand_key, help="View details"):
                st.session_state[f"show_details_{expand_key}"] = not st.session_state.get(f"show_details_{expand_key}", False)
        
        # Show manual scoring interface directly (always visible) - MATCHING plan.py
        key = f"qa_manual_score_{item_name}"
        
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
            st.session_state.qa_manual_scores[item_name] = manual_score
        
        # Show details if expanded
        if st.session_state.get(f"show_details_{expand_key}", False):
            st.info("ℹ️ This item requires manual assessment. Please rate based on your QA compliance evaluation using the slider above.")
            
            with st.expander("📋 Detailed Assessment Guidance", expanded=False):
                st.write(f"**Description:** {item_info['description']}")
                st.write(f"**Assessment Guidance:** {item_info['guidance']}")
                
                # Scoring criteria
                st.write("**Scoring Criteria:**")
                st.write("- **5.0**: Excellent - Exceeds requirements, comprehensive QA implementation, best practices implemented")
                st.write("- **4.0**: Good - Meets requirements well, thorough QA processes, good automation")
                st.write("- **3.0**: Satisfactory - Meets basic requirements, adequate QA processes, some automation")
                st.write("- **2.0**: Poor - Below requirements, incomplete QA processes, limited automation")
                st.write("- **1.0**: Failed - Does not meet requirements, inadequate QA processes, QA aspects missing")
                st.write("- **0.0**: Not Completed - Item not started, assessed, or not applicable")

def generate_weighted_qa_report():
    """Generate summary report - MATCHING plan.py style with 1 row summary table"""
    phase_achievement, overall_contribution = calculate_weighted_qa_score()
    
    report_content = f"""
# DO-178C ML Quality Assurance Phase Compliance Report (Summary)
**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

| Phase              | Phase Achievement (%) | Phase Weight | Weighted Score |
|:-------------------|---------------------:|------------:|--------------:|
| Quality Assurance  | {phase_achievement:.2f} | {PHASE_WEIGHT / 100:.2f} | {overall_contribution:.2f} |

**Total Weighted QA Score:** {overall_contribution:.2f} / {PHASE_WEIGHT}

"""
    return report_content

def main():
    st.title("🔍 DO-178C ML Quality Assurance Phase Dashboard")
    st.markdown("**ResNet50 Vehicle Classification Model - Quality Assurance Phase**")
    st.markdown(f"*Quality Assurance Phase Weight: {PHASE_WEIGHT}% of Total Certification*")
    
    # ENHANCED: Add initialization button and status - MATCHING plan.py
    st.sidebar.header("🚀 Quick Start")
    
    # Initialize all manual scores to 0.0 button
    if st.sidebar.button("🔄 Reset All QA Scores to Zero"):
        for item_name in QA_WEIGHTS.keys():
            key = f"qa_manual_score_{item_name}"
            st.session_state.qa_manual_scores[item_name] = 0.0
        st.sidebar.success("✅ All QA scores reset to 0.0")
    
    # Show manual items count
    total_items = len(QA_WEIGHTS)
    st.sidebar.info(f"📝 {total_items} manual QA items require your input")
    
    # Overview Dashboard - MATCHING plan.py SIMPLIFIED STYLE
    st.header("📊 Quality Assurance Compliance Overview")
    
    # Calculate weighted scores
    phase_achievement, overall_contribution = calculate_weighted_qa_score()
    
    # Main content - QA Checklist Items - REMOVED COMPLEX HEADER
    st.header("📋 Quality Assurance Checklist")
    st.info("💡 All Quality Assurance items are manual assessment. Scoring sliders are directly visible for easy entry.")
    
    for item_name, item_info in QA_CHECKLIST_ITEMS.items():
        render_weighted_qa_item(item_name, item_info)
        st.markdown("---")
    
    # Generate Report - MATCHING plan.py SIMPLE BUTTON
    if st.button("📄 Generate QA Compliance Report"):
        if any(score > 0 for score in st.session_state.qa_manual_scores.values()):
            report_content = generate_weighted_qa_report()
            
            # Display report
            st.markdown(report_content)
            
            # Download button
            st.download_button(
                label="📥 Download QA Report",
                data=report_content,
                file_name=f"qa_compliance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown"
            )
        else:
            st.warning("Please complete at least one QA assessment before generating report.")
    
    # Help section - UPDATED with new manual scoring info MATCHING plan.py
    with st.expander("ℹ️ Help & Documentation"):
        st.markdown(f"""
        ## How to Use This Quality Assurance Dashboard
        
        ### 1. Getting Started
        - **All scores start at 0.0** for a clean baseline
        - **All QA items** are manual assessment with direct scoring sliders
        - Use the "Reset All QA Scores to Zero" button to restart
        - All {len(QA_WEIGHTS)} items require your manual evaluation
        
        ### 2. Manual Entry Process
        - **All items** show scoring sliders immediately for easy entry
        - Score from 0.0 (not completed) to 5.0 (excellent)
        - Click 🔍 to expand detailed guidance for each item
        
        ### 3. Quality Assurance Scoring System (0.0 - 5.0 scale)
        
        **For all manual entry items (📝), use these guidelines:**
        
        - **5.0**: **Excellent** - Fully exceeds QA requirements, exceptional compliance
        - **4.5**: **Very Good** - Exceeds most QA requirements with minor gaps
        - **4.0**: **Good** - Meets all QA requirements well, solid compliance
        - **3.5**: **Above Average** - Meets QA requirements with room for improvement
        - **3.0**: **Satisfactory** - Meets basic QA requirements, acceptable baseline
        - **2.5**: **Below Average** - Partially meets QA requirements, some concerns
        - **2.0**: **Poor** - Minimal QA compliance, significant gaps
        - **1.5**: **Very Poor** - Major QA gaps, substantial non-compliance
        - **1.0**: **Failed** - Does not meet QA requirements, critical issues
        - **0.5**: **Critical Failure** - Significant non-compliance, major risks
        - **0.0**: **Not Completed** - Item not started, assessed, or not applicable
        
        **Tips for Manual Scoring:**
        - Be honest and objective in your assessments
        - Consider DO-178C QA requirements and ML-specific needs
        - Document rationale for scores in your project records
        - When in doubt, score conservatively and improve iteratively
        
        ### Item Types
        - **📝 Manual Entry**: Requires your assessment and scoring
        
        ### Quality Assurance Phase Weight: {PHASE_WEIGHT}%
        - **Planning Phase**: 8%
        - **Configuration Management Phase**: 8%
        - **Quality Assurance Phase** (this dashboard): {PHASE_WEIGHT}%
        - **Development Phases**: 40%
        - **V&V Phases**: 35%
        - **Supporting Phases**: 17%
        
        ### Scoring Methodology
        1. **Item Weights**: Each checklist item has a specific weight within QA phase
        2. **Phase Contribution**: (Item Score / 5) × Item Weight = Contribution to QA
        3. **Overall Contribution**: (Phase Achievement %) × Phase Weight = Certification %
        4. **QA Score**: Sum of all item contributions = X% out of {PHASE_WEIGHT}%
        
        ### Certification Context
        - **Total DO-178C Certification**: 100%
        - **Quality Assurance Phase**: {PHASE_WEIGHT}% (this dashboard)
        - **Planning Phase**: 8% (separate assessment)
        - **Configuration Management Phase**: 8% (separate assessment)
        - **Development Phases**: 40% (separate assessment)
        - **V&V Phases**: 35% (separate assessment)
        - **Supporting Phases**: 17% (separate assessment)
        
        ### Target Scores
        - **Safety-Critical Systems**: Minimum 95% overall certification
        - **QA Phase Target**: ~{PHASE_WEIGHT * 0.95:.1f}% out of {PHASE_WEIGHT}% ({95:.0f}% of QA phase)
        """)

if __name__ == "__main__":
    main()
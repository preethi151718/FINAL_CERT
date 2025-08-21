import streamlit as st
import importlib.util
import sys
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="DO-178C ML Compliance Suite",
    page_icon="🛩️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1f2937 0%, #374151 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1.5rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Phase definitions
PHASES = {
    "Planning": {
        "icon": "📋",
        "file": "plan.py"
    },
    "Development": {
        "icon": "⚙️", 
        "file": "dev.py"
    },
    "Quality Assurance": {
        "icon": "🔍",
        "file": "qa.py"
    },
    "Verification & Validation": {
        "icon": "✅",
        "file": "vv.py"
    },
    "Configuration Management": {
        "icon": "📁",
        "file": "cm.py"
    }
}

def check_file_exists(filename):
    """Check if a phase file exists"""
    return Path(filename).exists()

def load_and_execute_phase(filename):
    """Load and execute a phase file"""
    if not check_file_exists(filename):
        st.error(f"❌ File not found: {filename}")
        st.info("Please ensure the file exists in the same directory as main.py")
        return False
    
    try:
        # Read and execute the file content
        with open(filename, 'r', encoding='utf-8') as f:
            file_content = f.read()
        
        # Create a new namespace for the module
        module_namespace = {
            '__name__': '__main__',
            '__file__': filename,
            'st': st,  # Make streamlit available
        }
        
        # Copy current globals to avoid import issues
        module_namespace.update(globals())
        
        # Execute the file content
        exec(file_content, module_namespace)
        return True
        
    except Exception as e:
        st.error(f"❌ Error executing {filename}:")
        st.code(str(e))
        st.info("Please check the file for syntax errors or missing dependencies")
        return False

def main():
    # Sidebar navigation with radio buttons
    st.sidebar.title("🧭 DO-178C ML Compliance")
    
    # Create clean radio button options
    radio_options = ["🏠 Home"]
    for phase_name, phase_info in PHASES.items():
        radio_options.append(f"{phase_info['icon']} {phase_name}")
    
    # Radio button selection
    selected_option = st.sidebar.radio(
        "Select Phase:",
        radio_options,
        index=0
    )
    
    # Parse selection
    if selected_option.startswith("🏠"):
        selected_phase = "Home"
    else:
        # Extract phase name from the radio option
        for phase_name in PHASES.keys():
            if phase_name in selected_option:
                selected_phase = phase_name
                break
        else:
            selected_phase = "Home"
    
    # Main content area
    if selected_phase == "Home":
        # Simple home page
        st.markdown("""
        <div class="main-header">
            <h1>🛩️ DO-178C ML Compliance Suite</h1>
            <p>Machine Learning System Certification Dashboard</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("## Welcome to DO-178C ML Compliance")
        st.markdown("Select a compliance phase from the sidebar to begin your assessment.")
        
        # Simple overview
        st.markdown("### Available Phases:")
        for phase_name, phase_info in PHASES.items():
            st.markdown(f"**{phase_info['icon']} {phase_name}** - Click in sidebar to access")
    
    else:
        # Load selected phase directly
        if selected_phase in PHASES:
            phase_info = PHASES[selected_phase]
            
            # Simple phase header
            st.markdown(f"# {phase_info['icon']} {selected_phase}")
            st.markdown("---")
            
            # Load and execute the phase file
            load_and_execute_phase(phase_info["file"])

if __name__ == "__main__":
    main()
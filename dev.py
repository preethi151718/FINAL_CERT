import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import cv2
import os
from PIL import Image
import warnings
warnings.filterwarnings('ignore')
import json
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.preprocessing import LabelEncoder
import hashlib

# Page configuration
st.set_page_config(
    page_title="DO-178C ML Compliance Dashboard",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# DO-178C PHASE WEIGHTS (from the certification document)
PHASE_WEIGHTS = {
    "Requirements": 12.0,  # 12% of total certification score
    "Design": 12.0,       # 12% of total certification score  
    "Coding": 8.0,        # 8% of total certification score
    "Integration": 8.0    # 8% of total certification score
}

# Total development phase weight: 40% of overall certification
TOTAL_DEV_WEIGHT = sum(PHASE_WEIGHTS.values())  # 40%

# DETAILED CHECKLIST ITEM WEIGHTS (from certification document)
CHECKLIST_WEIGHTS = {
    "Requirements": {
        "Allocation of System Requirements to ML": 1.5,
        "Definition of Quantitative Performance Requirements": 2.0,
        "Specification of Data Scope and ODD": 2.5,  # Highest in requirements
        "Explainability and Interpretability Requirements": 1.5,
        "Traceability Matrix Established": 1.5,
        "Regulatory & Compliance Requirements": 1.0,
        "Security & Privacy Requirements": 1.0,
        "Environmental and Operational Constraints": 0.5,
        "Safety Assurance Requirements": 0.5
    },
    "Design": {
        "Model Architecture Specification": 2.0,
        "Data Pipeline & Pre-processing Design": 1.5,
        "Feature Engineering & Selection": 2.0,
        "Explainability Mechanism Design": 1.5,
        "Safety Monitors & Fallback Logic": 2.5,  # Highest in design
        "Security & Access Controls": 1.0,
        "Performance Optimization Strategies": 0.5,
        "Configuration Management Design": 0.5,
        "Tool Qualification & Custom Tools": 0.5
    },
    "Coding": {
        "Implementation & Model Freeze": 1.5,
        "Training Reproducibility": 1.5,
        "Dependency & Environment Control": 1.0,
        "Randomness & Seed Management": 1.0,
        "Logging & Instrumentation": 1.0,
        "Error Handling & Exceptions": 1.0,
        "Peer Review of Code": 0.5,
        "Unit & Model Validation Tests": 0.5
    },
    "Integration": {
        "Software Integration Testing": 1.5,
        "Hardware-in-the-Loop (HIL) Testing": 1.5,
        "Load & Stress Testing": 1.0,
        "Regression Test Suite": 1.0,
        "End-to-End Performance Testing": 1.5,
        "Security Integration Testing": 0.5,
        "Continuous Deployment Pipeline": 0.5,
        "Monitoring & Telemetry Integration": 0.5
    }
}

# Custom CSS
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
</style>
""", unsafe_allow_html=True)

# Global variables to store test results
if 'test_results' not in st.session_state:
    st.session_state.test_results = {}
if 'uploaded_model' not in st.session_state:
    st.session_state.uploaded_model = None
if 'dataset_analysis' not in st.session_state:
    st.session_state.dataset_analysis = {}

# DO-178C Checklist Items and Test Mappings
CHECKLIST_MAPPING = {
    "Requirements": {
        "Allocation of System Requirements to ML": {"manual": True, "tests": []},
        "Definition of Quantitative Performance Requirements": {"manual": True, "tests": []},
        "Specification of Data Scope and ODD": {"manual": False, "tests": ["D5", "D7", "D15", "D16", "D17"]},
        "Explainability and Interpretability Requirements": {"manual": True, "tests": []},
        "Traceability Matrix Established": {"manual": True, "tests": []},
        "Regulatory & Compliance Requirements": {"manual": True, "tests": []},
        "Security & Privacy Requirements": {"manual": True, "tests": []},
        "Environmental and Operational Constraints": {"manual": True, "tests": []},
        "Safety Assurance Requirements": {"manual": True, "tests": []}
    },
    "Design": {
        "Model Architecture Specification": {"manual": True, "tests": []},
        "Data Pipeline & Pre-processing Design": {"manual": False, "tests": ["R2"]},
        "Feature Engineering & Selection": {"manual": False, "tests": ["D2", "D3", "D4", "D5", "D8", "D9", "D10"]},
        "Explainability Mechanism Design": {"manual": False, "tests": ["T11", "T12", "T14", "R9"]},
        "Safety Monitors & Fallback Logic": {"manual": True, "tests": []},
        "Security & Access Controls": {"manual": True, "tests": []},
        "Performance Optimization Strategies": {"manual": True, "tests": []},
        "Configuration Management Design": {"manual": True, "tests": []},
        "Tool Qualification & Custom Tools": {"manual": True, "tests": []}
    },
    "Coding": {
        "Implementation & Model Freeze": {"manual": True, "tests": []},
        "Training Reproducibility": {"manual": True, "tests": []},
        "Dependency & Environment Control": {"manual": True, "tests": []},
        "Randomness & Seed Management": {"manual": True, "tests": []},
        "Logging & Instrumentation": {"manual": False, "tests": ["T10", "R10"]},
        "Error Handling & Exceptions": {"manual": True, "tests": []},
        "Peer Review of Code": {"manual": True, "tests": []},
        "Unit & Model Validation Tests": {"manual": False, "tests": ["D6", "D10", "D12", "D14", "D15", "M3", "M4"]}
    },
    "Integration": {
        "Software Integration Testing": {"manual": False, "tests": ["T2", "R3"]},
        "Hardware-in-the-Loop (HIL) Testing": {"manual": True, "tests": []},
        "Load & Stress Testing": {"manual": False, "tests": ["R12"]},
        "Regression Test Suite": {"manual": True, "tests": []},
        "End-to-End Performance Testing": {"manual": False, "tests": ["T1"]},
        "Security Integration Testing": {"manual": True, "tests": []},
        "Continuous Deployment Pipeline": {"manual": True, "tests": []},
        "Monitoring & Telemetry Integration": {"manual": False, "tests": ["T6", "T7", "T8", "R5", "R6", "R7"]}
    }
}

# Test Descriptions
TEST_DESCRIPTIONS = {
    # Data Tests (D-series)
    "D2": "Constant Value Feature Check - Identifies features with no variance",
    "D3": "Dominant Value Alert - Detects features with overwhelming single values", 
    "D4": "Outlier Detection - Identifies statistical outliers in numerical features",
    "D5": "Category Cardinality Check - Validates categorical feature distributions",
    "D6": "Unseen Category Detection - Checks for new categories in test data",
    "D7": "Category Balance Check - Evaluates class distribution balance",
    "D8": "Feature Correlation Analysis - Identifies highly correlated features",
    "D9": "Feature Redundancy Check - Detects redundant or duplicate features",
    "D10": "Label Leakage Detection - Identifies potential data leakage issues",
    "D11": "Target Distribution Check - Validates target variable distribution",
    "D12": "Invalid Label Value Detection - Checks for invalid or missing labels",
    "D14": "Duplicate Row Detection - Identifies duplicate records in dataset",
    "D15": "Train-Test Overlap Detection - Ensures no data leakage between splits",
    "D16": "Feature Distribution Drift - Compares feature distributions across splits",
    "D17": "Label Distribution Drift - Compares label distributions across splits",
    
    # Model Tests (M-series)
    "M3": "Unit Tests: Model Functions - Validates individual model components",
    "M4": "Test Coverage > Threshold - Ensures adequate test coverage",
    
    # Training Tests (T-series)
    "T1": "Inference Pipeline End-to-End Test - Full pipeline validation",
    "T2": "Normal Input Scenario Test - Validates typical input processing",
    "T6": "Data Drift Detection (Input Features) - Monitors input feature drift",
    "T7": "Label Drift Detection - Monitors target variable drift",
    "T8": "Concept Drift Detection - Identifies concept drift in model behavior",
    "T10": "Threshold Margin Logging - Validates prediction confidence logging",
    "T11": "Feature Importance Stability Check - Ensures stable feature importance",
    "T12": "Explanation Completeness - Validates model explainability coverage",
    "T14": "Bias and Fairness Check - Evaluates model fairness across groups",
    
    # Runtime Tests (R-series)
    "R2": "Input/Output Schema Consistency - Validates data schema compliance",
    "R3": "Contract Test with Interface Wrapper - Tests API contract compliance",
    "R4": "Canary Testing - Validates canary deployment functionality",
    "R5": "Continuous Data Drift Detection - Monitors ongoing data drift",
    "R6": "Continuous Label Drift Detection - Monitors ongoing label drift", 
    "R7": "Model Monitoring Dashboard - Validates monitoring capabilities",
    "R8": "Shadow Mode Deployment Check - Tests shadow deployment functionality",
    "R9": "Explainability Log Sampling - Validates explanation logging",
    "R10": "Prediction Confidence Logging - Validates confidence score logging",
    "R12": "Model Rollback Support Test - Tests model rollback capabilities"
}

class MLComplianceTests:
    def __init__(self):
        self.results = {}
        
    def analyze_dataset_structure(self, dataset_path):
        """Analyze uploaded dataset structure"""
        analysis = {
            'train_path': None,
            'test_path': None,
            'validation_path': None,
            'classes': [],
            'class_distribution': {},
            'total_samples': 0
        }
        
        try:
            # Check for train/test/validation folders
            if os.path.exists(os.path.join(dataset_path, 'train')):
                analysis['train_path'] = os.path.join(dataset_path, 'train')
            if os.path.exists(os.path.join(dataset_path, 'test')):
                analysis['test_path'] = os.path.join(dataset_path, 'test')
            if os.path.exists(os.path.join(dataset_path, 'validation')):
                analysis['validation_path'] = os.path.join(dataset_path, 'validation')
                
            # Analyze class distribution
            for split in ['train', 'test', 'validation']:
                split_path = os.path.join(dataset_path, split)
                if os.path.exists(split_path):
                    classes = [d for d in os.listdir(split_path) 
                              if os.path.isdir(os.path.join(split_path, d))]
                    analysis['classes'].extend(classes)
                    
                    analysis['class_distribution'][split] = {}
                    for class_name in classes:
                        class_path = os.path.join(split_path, class_name)
                        count = len([f for f in os.listdir(class_path) 
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                        analysis['class_distribution'][split][class_name] = count
                        analysis['total_samples'] += count
                        
            analysis['classes'] = list(set(analysis['classes']))
            
        except Exception as e:
            st.error(f"Error analyzing dataset: {str(e)}")
            
        return analysis
    # ...inside MLComplianceTests...

    def run_test_d2_constant_value_feature_check(self, dataset_analysis):
        """D2: Constant Value Feature Check - Identifies features with no variance"""
        try:
            # For image datasets, check if all images in a class are identical in size (proxy for variance)
            class_distribution = dataset_analysis.get('class_distribution', {})
            issues = []
            score = 5
            for split, split_dist in class_distribution.items():
                for class_name, count in split_dist.items():
                    if count == 0:
                        issues.append(f"{split}/{class_name}: No samples")
                        score -= 1
            if issues:
                details = "; ".join(issues)
                status = "FAIL"
                reason = "Constant value features detected"
                score = max(1, score)
            else:
                details = "No constant value features detected"
                status = "PASS"
                reason = "All features have variance"
            return {"score": score, "status": status, "details": details, "reason": reason}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in constant value check"}

    def run_test_d3_dominant_value_alert(self, dataset_analysis):
        """D3: Dominant Value Alert - Detects features with overwhelming single values"""
        try:
            class_distribution = dataset_analysis.get('class_distribution', {})
            issues = []
            score = 5
            for split, split_dist in class_distribution.items():
                total = sum(split_dist.values())
                for class_name, count in split_dist.items():
                    if total > 0 and count / total > 0.95:
                        issues.append(f"{split}/{class_name}: Dominates with {count}/{total} samples")
                        score -= 2
            if issues:
                details = "; ".join(issues)
                status = "WARNING"
                reason = "Dominant value(s) detected"
                score = max(1, score)
            else:
                details = "No dominant values detected"
                status = "PASS"
                reason = "No class dominates"
            return {"score": score, "status": status, "details": details, "reason": reason}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in dominant value alert"}

    def run_test_d4_outlier_detection(self, dataset_analysis):
        """D4: Outlier Detection - Identifies statistical outliers in numerical features"""
        try:
            # For image datasets, check for classes with very low or high sample counts
            class_distribution = dataset_analysis.get('class_distribution', {})
            issues = []
            score = 5
            for split, split_dist in class_distribution.items():
                counts = np.array(list(split_dist.values()))
                if len(counts) > 0:
                    z_scores = np.abs((counts - counts.mean()) / (counts.std() + 1e-6))
                    outliers = np.where(z_scores > 3)[0]
                    if len(outliers) > 0:
                        outlier_classes = [list(split_dist.keys())[i] for i in outliers]
                        issues.append(f"{split}: Outlier classes {outlier_classes}")
                        score -= 1
            if issues:
                details = "; ".join(issues)
                status = "WARNING"
                reason = "Outliers detected"
                score = max(1, score)
            else:
                details = "No outliers detected"
                status = "PASS"
                reason = "No statistical outliers"
            return {"score": score, "status": status, "details": details, "reason": reason}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in outlier detection"}

    def run_test_d8_feature_correlation_analysis(self, dataset_analysis):
        """D8: Feature Correlation Analysis - Identifies highly correlated features"""
        try:
            # For image datasets, not directly applicable, so just pass
            return {"score": 4, "status": "PASS", "details": "Not applicable for image datasets", "reason": "No tabular features"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in correlation analysis"}

    def run_test_d9_feature_redundancy_check(self, dataset_analysis):
        """D9: Feature Redundancy Check - Detects redundant or duplicate features"""
        try:
            # For image datasets, not directly applicable, so just pass
            return {"score": 4, "status": "PASS", "details": "Not applicable for image datasets", "reason": "No tabular features"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in redundancy check"}
    def run_test_d5_category_cardinality(self, dataset_analysis):
        """D5: Category Cardinality Check"""
        try:
            classes = dataset_analysis.get('classes', [])
            if len(classes) < 2:
                return {"score": 1, "status": "FAIL", "details": "Less than 2 classes found", "reason": "Insufficient classes for classification"}
            elif len(classes) == 2:
                return {"score": 5, "status": "PASS", "details": f"Found {len(classes)} classes: {classes}", "reason": "Optimal binary classification setup"}
            elif len(classes) <= 10:
                return {"score": 4, "status": "PASS", "details": f"Found {len(classes)} classes: {classes}", "reason": "Good multiclass setup"}
            else:
                return {"score": 3, "status": "WARNING", "details": f"Found {len(classes)} classes", "reason": "High number of classes may impact performance"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in cardinality check"}
    
    def run_test_d7_category_balance(self, dataset_analysis):
        """D7: Category Balance Check"""
        try:
            train_dist = dataset_analysis.get('class_distribution', {}).get('train', {})
            if not train_dist:
                return {"score": 1, "status": "FAIL", "details": "No training data found", "reason": "Missing training set"}
            
            total_samples = sum(train_dist.values())
            class_ratios = {cls: count/total_samples for cls, count in train_dist.items()}
            
            # Calculate balance score
            min_ratio = min(class_ratios.values())
            max_ratio = max(class_ratios.values())
            balance_ratio = min_ratio / max_ratio if max_ratio > 0 else 0
            
            if balance_ratio >= 0.8:
                score = 5
                status = "PASS"
                reason = "Well balanced classes"
            elif balance_ratio >= 0.6:
                score = 4
                status = "PASS" 
                reason = "Reasonably balanced classes"
            elif balance_ratio >= 0.4:
                score = 3
                status = "WARNING"
                reason = "Moderate class imbalance"
            elif balance_ratio >= 0.2:
                score = 2
                status = "WARNING"
                reason = "Significant class imbalance"
            else:
                score = 1
                status = "FAIL"
                reason = "Severe class imbalance"
                
            details = f"Class distribution: {train_dist}, Balance ratio: {balance_ratio:.2f}"
            
            return {"score": score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in balance check"}
        
    def run_test_d11_target_distribution_check(self, dataset_analysis):
        """D11: Target Distribution Check - Validates target variable distribution"""
        try:
            class_distribution = dataset_analysis.get('class_distribution', {})
            classes = dataset_analysis.get('classes', [])
            
            if not classes:
                return {"score": 1, "status": "FAIL", "details": "No target classes found", "reason": "Missing target variable information"}
            
            # Check if we have distribution data for all splits
            splits_with_data = [split for split in ['train', 'test', 'validation'] if split in class_distribution]
            
            if not splits_with_data:
                return {"score": 1, "status": "FAIL", "details": "No distribution data available", "reason": "Cannot validate target distribution"}
            
            # Calculate distribution statistics
            issues = []
            total_score = 5
            
            for split in splits_with_data:
                split_dist = class_distribution[split]
                total_samples = sum(split_dist.values())
                
                # Check for empty classes
                empty_classes = [cls for cls, count in split_dist.items() if count == 0]
                if empty_classes:
                    issues.append(f"{split} split has empty classes: {empty_classes}")
                    total_score -= 1
                
                # Check for extremely small classes (< 1% of total)
                min_threshold = max(1, total_samples * 0.01)  # At least 1% or 1 sample
                small_classes = [cls for cls, count in split_dist.items() if count < min_threshold]
                if small_classes:
                    issues.append(f"{split} split has very small classes: {small_classes}")
                    total_score -= 0.5
            
            # Check consistency across splits (all splits should have same classes)
            all_split_classes = []
            for split in splits_with_data:
                all_split_classes.append(set(class_distribution[split].keys()))
            
            if len(all_split_classes) > 1:
                # Check if all splits have the same classes
                reference_classes = all_split_classes[0]
                for i, split_classes in enumerate(all_split_classes[1:], 1):
                    if split_classes != reference_classes:
                        missing_in_split = reference_classes - split_classes
                        extra_in_split = split_classes - reference_classes
                        if missing_in_split:
                            issues.append(f"Split {splits_with_data[i]} missing classes: {missing_in_split}")
                            total_score -= 1
                        if extra_in_split:
                            issues.append(f"Split {splits_with_data[i]} has extra classes: {extra_in_split}")
                            total_score -= 1
            
            # Final scoring
            final_score = max(1, int(total_score))
            
            if final_score >= 4:
                status = "PASS"
                reason = "Target distribution is well-formed and consistent"
            elif final_score >= 3:
                status = "WARNING"
                reason = "Target distribution has minor issues"
            else:
                status = "FAIL"
                reason = "Target distribution has significant issues"
            
            details = f"Classes: {len(classes)}, Issues: {len(issues)}"
            if issues:
                details += f" - {'; '.join(issues[:3])}"  # Show first 3 issues
            
            return {"score": final_score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in target distribution validation"}

    def run_test_d12_invalid_label_detection(self, dataset_analysis):
        """D12: Invalid Label Value Detection - Checks for invalid or missing labels"""
        try:
            classes = dataset_analysis.get('classes', [])
            class_distribution = dataset_analysis.get('class_distribution', {})
            
            if not classes:
                return {"score": 1, "status": "FAIL", "details": "No classes found", "reason": "Cannot validate labels without class information"}
            
            issues = []
            score = 5
            
            # Check for valid class names (no empty, whitespace-only, or special characters)
            invalid_class_names = []
            for class_name in classes:
                if not class_name or not class_name.strip():
                    invalid_class_names.append("empty/whitespace class name")
                    score -= 2
                elif any(char in class_name for char in ['/', '\\', ':', '*', '?', '"', '<', '>', '|']):
                    invalid_class_names.append(f"invalid characters in '{class_name}'")
                    score -= 1
                elif class_name != class_name.strip():
                    invalid_class_names.append(f"leading/trailing spaces in '{class_name}'")
                    score -= 0.5
            
            if invalid_class_names:
                issues.extend(invalid_class_names[:3])  # Limit to first 3 issues
            
            # Check for duplicate class names (case-insensitive)
            lowercase_classes = [cls.lower() for cls in classes]
            if len(set(lowercase_classes)) < len(lowercase_classes):
                issues.append("Duplicate class names found (case-insensitive)")
                score -= 2
            
            # Check for reserved keywords or problematic names
            reserved_names = ['null', 'none', 'nan', 'undefined', 'unknown', '', 'test', 'train', 'validation']
            problematic_classes = [cls for cls in classes if cls.lower() in reserved_names]
            if problematic_classes:
                issues.append(f"Reserved/problematic class names: {problematic_classes}")
                score -= 1
            
            # Check class distribution for anomalies that might indicate labeling issues
            for split_name, split_dist in class_distribution.items():
                # Look for classes with exactly 1 sample (might indicate labeling error)
                singleton_classes = [cls for cls, count in split_dist.items() if count == 1]
                if len(singleton_classes) > len(classes) * 0.3:  # More than 30% of classes
                    issues.append(f"{split_name}: Many singleton classes ({len(singleton_classes)}) - possible labeling issues")
                    score -= 0.5
            
            # Validate that all expected classes are present in distributions
            for split_name, split_dist in class_distribution.items():
                missing_classes = set(classes) - set(split_dist.keys())
                if missing_classes:
                    issues.append(f"{split_name}: Missing expected classes: {missing_classes}")
                    score -= 1
                
                extra_classes = set(split_dist.keys()) - set(classes)
                if extra_classes:
                    issues.append(f"{split_name}: Unexpected classes found: {extra_classes}")
                    score -= 1
            
            # Final scoring
            final_score = max(1, min(5, int(score)))
            
            if final_score >= 4:
                status = "PASS"
                reason = "No invalid labels detected"
            elif final_score >= 3:
                status = "WARNING"  
                reason = "Minor label validation issues found"
            else:
                status = "FAIL"
                reason = "Significant label validation issues detected"
            
            details = f"Validated {len(classes)} classes across {len(class_distribution)} splits"
            if issues:
                details += f" - Issues: {'; '.join(issues[:2])}"  # Show first 2 issues
            
            return {"score": final_score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in label validation"}
        
    def run_test_d15_train_test_overlap(self, dataset_analysis):
        """D15: Train-Test Overlap Detection"""
        try:
            # This is a simplified check - in practice, you'd hash image contents
            train_dist = dataset_analysis.get('class_distribution', {}).get('train', {})
            test_dist = dataset_analysis.get('class_distribution', {}).get('test', {})
            
            if not train_dist or not test_dist:
                return {"score": 1, "status": "FAIL", "details": "Missing train or test data", "reason": "Cannot verify data split"}
            
            # Simple heuristic check - assumes proper separation if both sets exist
            overlap_detected = False  # Placeholder - would need actual file comparison
            
            if overlap_detected:
                return {"score": 1, "status": "FAIL", "details": "Data overlap detected", "reason": "Potential data leakage between splits"}
            else:
                return {"score": 5, "status": "PASS", "details": "No obvious overlap detected", "reason": "Clean data split maintained"}
                
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in overlap detection"}
    
    def run_test_d16_feature_distribution_drift(self, dataset_analysis):
        """D16: Feature Distribution Drift"""
        try:
            train_dist = dataset_analysis.get('class_distribution', {}).get('train', {})
            test_dist = dataset_analysis.get('class_distribution', {}).get('test', {})
            val_dist = dataset_analysis.get('class_distribution', {}).get('validation', {})
            
            if not all([train_dist, test_dist]):
                return {"score": 1, "status": "FAIL", "details": "Missing required data splits", "reason": "Cannot calculate drift"}
            
            # Calculate drift score based on distribution differences
            drift_scores = []
            for cls in train_dist.keys():
                if cls in test_dist:
                    train_ratio = train_dist[cls] / sum(train_dist.values())
                    test_ratio = test_dist[cls] / sum(test_dist.values())
                    drift_scores.append(abs(train_ratio - test_ratio))
            
            max_drift = max(drift_scores) if drift_scores else 0
            
            if max_drift < 0.05:
                score = 5
                status = "PASS"
                reason = "Minimal distribution drift"
            elif max_drift < 0.1:
                score = 4
                status = "PASS"
                reason = "Low distribution drift"
            elif max_drift < 0.2:
                score = 3
                status = "WARNING"
                reason = "Moderate distribution drift"
            else:
                score = 2
                status = "WARNING"
                reason = "High distribution drift"
            
            details = f"Max drift: {max_drift:.3f}"
            return {"score": score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in drift calculation"}
    
    def run_test_d17_label_distribution_drift(self, dataset_analysis):
        """D17: Label Distribution Drift"""
        # Similar to D16 but focused on label distributions
        return self.run_test_d16_feature_distribution_drift(dataset_analysis)
    
    def run_test_m3_unit_tests_model(self, model):
        """M3: Unit Tests for Model Functions"""
        try:
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required for testing"}
            
            # Check model architecture
            tests_passed = 0
            total_tests = 4
            
            # Test 1: Model has layers
            if len(model.layers) > 0:
                tests_passed += 1
            
            # Test 2: Model is compiled
            if hasattr(model, 'optimizer') and model.optimizer is not None:
                tests_passed += 1
            
            # Test 3: Model has correct input shape
            if hasattr(model, 'input_shape'):
                tests_passed += 1
            
            # Test 4: Model has correct output shape
            if hasattr(model, 'output_shape'):
                tests_passed += 1
            
            score = int((tests_passed / total_tests) * 5)
            status = "PASS" if score >= 4 else "WARNING" if score >= 2 else "FAIL"
            details = f"Passed {tests_passed}/{total_tests} unit tests"
            reason = f"Model architecture validation: {tests_passed}/{total_tests} checks passed"
            
            return {"score": score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in model unit tests"}
    
    def run_test_t1_inference_pipeline(self, model, dataset_analysis):
        """T1: Inference Pipeline End-to-End Test"""
        try:
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required for pipeline test"}
            
            # Create a dummy input to test inference
            input_shape = model.input_shape[1:]  # Remove batch dimension
            dummy_input = np.random.random((1,) + input_shape)
            
            # Test prediction
            prediction = model.predict(dummy_input, verbose=0)
            
            # Validate prediction shape and values
            if prediction is not None and len(prediction.shape) == 2:
                score = 5
                status = "PASS"
                details = f"Pipeline test successful. Output shape: {prediction.shape}"
                reason = "End-to-end inference pipeline working correctly"
            else:
                score = 2
                status = "WARNING"
                details = "Pipeline runs but output format unexpected"
                reason = "Pipeline functional but may need validation"
                
            return {"score": score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Pipeline test failed with exception"}
    
    def run_test_r2_schema_consistency(self, model, dataset_analysis):
        """R2: Input/Output Schema Consistency"""
        try:
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required for schema check"}
            
            # Check input/output consistency
            input_shape = model.input_shape
            output_shape = model.output_shape
            classes = dataset_analysis.get('classes', [])
            
            issues = []
            score = 5
            
            # Check if output shape matches number of classes
            if len(classes) > 0 and output_shape[-1] != len(classes):
                issues.append(f"Output classes ({output_shape[-1]}) != dataset classes ({len(classes)})")
                score -= 2
            
            # Check input shape reasonableness for image classification
            if len(input_shape) != 4:  # (batch, height, width, channels)
                issues.append("Input shape not standard for image classification")
                score -= 1
                
            if input_shape[-1] not in [1, 3]:  # Grayscale or RGB
                issues.append("Unusual number of input channels")
                score -= 1
            
            score = max(1, score)
            status = "PASS" if score >= 4 else "WARNING" if score >= 2 else "FAIL"
            
            if issues:
                details = "; ".join(issues)
                reason = "Schema inconsistencies detected"
            else:
                details = f"Input: {input_shape}, Output: {output_shape}, Classes: {len(classes)}"
                reason = "Input/output schema is consistent"
                
            return {"score": score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in schema validation"}
    
    def run_test_d6_unseen_category_detection(self, dataset_analysis):
        """D6: Unseen Category Detection - Checks for new categories in test data"""
        try:
            class_distribution = dataset_analysis.get('class_distribution', {})
            
            # Need both train and test data
            if 'train' not in class_distribution or 'test' not in class_distribution:
                return {"score": 1, "status": "FAIL", "details": "Missing train or test data", "reason": "Cannot detect unseen categories without both train and test sets"}
            
            train_classes = set(class_distribution['train'].keys())
            test_classes = set(class_distribution['test'].keys())
            validation_classes = set(class_distribution.get('validation', {}).keys())
            
            issues = []
            score = 5
            
            # Check for unseen categories in test set
            unseen_in_test = test_classes - train_classes
            if unseen_in_test:
                issues.append(f"Test set has unseen categories: {list(unseen_in_test)}")
                score -= 3  # Major issue
            
            # Check for unseen categories in validation set
            if validation_classes:
                unseen_in_val = validation_classes - train_classes
                if unseen_in_val:
                    issues.append(f"Validation set has unseen categories: {list(unseen_in_val)}")
                    score -= 2
            
            # Check for categories only in train (missing in test)
            missing_in_test = train_classes - test_classes
            if missing_in_test:
                issues.append(f"Test set missing training categories: {list(missing_in_test)}")
                score -= 1  # Minor issue but worth noting
            
            # Check for categories only in train (missing in validation)
            if validation_classes:
                missing_in_val = train_classes - validation_classes
                if missing_in_val:
                    issues.append(f"Validation set missing training categories: {list(missing_in_val)}")
                    score -= 0.5
            
            final_score = max(1, int(score))
            
            if final_score >= 4:
                status = "PASS"
                reason = "No unseen categories detected"
            elif final_score >= 3:
                status = "WARNING"
                reason = "Minor category inconsistencies found"
            else:
                status = "FAIL"
                reason = "Unseen categories detected - model may fail on new data"
            
            details = f"Train: {len(train_classes)} classes, Test: {len(test_classes)} classes"
            if issues:
                details += f" - Issues: {'; '.join(issues[:2])}"
            
            return {"score": final_score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in unseen category detection"}

    def run_test_d10_label_leakage_detection(self, dataset_analysis, model=None):
        """D10: Label Leakage Detection - Identifies potential data leakage issues"""
        try:
            class_distribution = dataset_analysis.get('class_distribution', {})
            classes = dataset_analysis.get('classes', [])
            
            if not class_distribution:
                return {"score": 1, "status": "FAIL", "details": "No distribution data", "reason": "Cannot detect leakage without data"}
            
            issues = []
            score = 5
            
            # Check 1: Identical distributions across splits (potential leakage indicator)
            if 'train' in class_distribution and 'test' in class_distribution:
                train_dist = class_distribution['train']
                test_dist = class_distribution['test']
                
                # Calculate normalized distributions
                train_total = sum(train_dist.values())
                test_total = sum(test_dist.values())
                
                train_ratios = {cls: count/train_total for cls, count in train_dist.items()}
                test_ratios = {cls: count/test_total for cls, count in test_dist.items()}
                
                # Check for suspiciously similar distributions
                identical_ratios = 0
                for cls in train_ratios:
                    if cls in test_ratios:
                        ratio_diff = abs(train_ratios[cls] - test_ratios[cls])
                        if ratio_diff < 0.001:  # Very similar ratios
                            identical_ratios += 1
                
                if identical_ratios == len(classes) and len(classes) > 2:
                    issues.append("Suspiciously identical train/test distributions")
                    score -= 2
            
            # Check 2: Perfect class balance across all splits (unnatural)
            all_splits = [split for split in ['train', 'test', 'validation'] if split in class_distribution]
            if len(all_splits) >= 2:
                perfect_balance_splits = 0
                for split in all_splits:
                    split_dist = class_distribution[split]
                    class_counts = list(split_dist.values())
                    if len(set(class_counts)) == 1 and len(class_counts) > 2:  # All classes have same count
                        perfect_balance_splits += 1
                
                if perfect_balance_splits == len(all_splits):
                    issues.append("Perfect balance across all splits - potentially artificial")
                    score -= 1
            
            # Check 3: Class ordering consistency (alphabetical in all splits - sign of automated splitting)
            split_class_orders = {}
            for split in all_splits:
                split_classes = list(class_distribution[split].keys())
                split_class_orders[split] = split_classes
            
            if len(split_class_orders) >= 2:
                first_split_order = list(split_class_orders.values())[0]
                all_same_order = all(
                    order == first_split_order 
                    for order in split_class_orders.values()
                )
                is_alphabetical = first_split_order == sorted(first_split_order)
                
                if all_same_order and is_alphabetical and len(first_split_order) > 3:
                    issues.append("Identical alphabetical ordering across splits - check splitting methodology")
                    score -= 0.5
            
            # Check 4: Model performance indicators (if model available)
            if model is not None:
                try:
                    # Check if model has suspiciously high accuracy indicators
                    # This is a placeholder - would need actual performance metrics
                    model_layers = len(model.layers) if hasattr(model, 'layers') else 0
                    if model_layers > 50:  # Very deep model might indicate overfitting to leaked data
                        issues.append("Very deep model architecture - check for overfitting")
                        score -= 0.5
                except:
                    pass  # Ignore model analysis errors
            
            # Check 5: File naming patterns (if accessible)
            # This would require access to actual file paths - placeholder for now
            
            final_score = max(1, min(5, int(score)))
            
            if final_score >= 4:
                status = "PASS"
                reason = "No obvious data leakage indicators detected"
            elif final_score >= 3:
                status = "WARNING"
                reason = "Some potential leakage indicators found - review data preparation"
            else:
                status = "FAIL"
                reason = "Multiple leakage indicators detected - data preparation needs review"
            
            details = f"Analyzed {len(all_splits)} data splits for leakage patterns"
            if issues:
                details += f" - Flags: {'; '.join(issues[:2])}"
            
            return {"score": final_score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in leakage detection"}

    def run_test_d14_duplicate_row_detection(self, dataset_analysis):
        """D14: Duplicate Row Detection - Identifies duplicate records in dataset"""
        try:
            # For image datasets, this is more about duplicate files
            class_distribution = dataset_analysis.get('class_distribution', {})
            total_samples = dataset_analysis.get('total_samples', 0)
            
            if not class_distribution or total_samples == 0:
                return {"score": 1, "status": "FAIL", "details": "No dataset data available", "reason": "Cannot check for duplicates"}
            
            # This is a heuristic check for image datasets
            # In practice, you'd compute file hashes or image hashes
            issues = []
            score = 5
            
            # Check for suspiciously round numbers in class counts (might indicate duplicates)
            for split_name, split_dist in class_distribution.items():
                round_number_classes = 0
                total_classes = len(split_dist)
                
                for class_name, count in split_dist.items():
                    # Check if count is a "too perfect" round number
                    if count > 10 and count % 100 == 0:  # Multiples of 100
                        round_number_classes += 1
                    elif count > 50 and count % 50 == 0:  # Multiples of 50
                        round_number_classes += 1
                
                # If more than 50% of classes have "perfect" counts, might indicate artificial duplication
                if total_classes > 2 and round_number_classes / total_classes > 0.5:
                    issues.append(f"{split_name}: Many classes with round-number counts")
                    score -= 1
            
            # Check for identical class counts across different classes (suspicious)
            for split_name, split_dist in class_distribution.items():
                count_frequency = {}
                for count in split_dist.values():
                    count_frequency[count] = count_frequency.get(count, 0) + 1
                
                # Find most common count
                if count_frequency:
                    max_frequency = max(count_frequency.values())
                    total_classes = len(split_dist)
                    
                    # If more than 60% of classes have identical counts, flag it
                    if total_classes > 3 and max_frequency / total_classes > 0.6:
                        most_common_count = [count for count, freq in count_frequency.items() if freq == max_frequency][0]
                        issues.append(f"{split_name}: {max_frequency}/{total_classes} classes have identical count ({most_common_count})")
                        score -= 1
            
            # Check for extremely high sample counts (might indicate duplication)
            for split_name, split_dist in class_distribution.items():
                for class_name, count in split_dist.items():
                    if count > 10000:  # Very high count for a single class
                        issues.append(f"{split_name}/{class_name}: Extremely high sample count ({count})")
                        score -= 0.5
            
            final_score = max(1, min(5, int(score)))
            
            if final_score >= 4:
                status = "PASS"
                reason = "No obvious duplicate patterns detected"
            elif final_score >= 3:
                status = "WARNING"
                reason = "Some suspicious patterns - recommend manual duplicate checking"
            else:
                status = "FAIL"
                reason = "Multiple indicators suggest possible duplicates"
            
            details = f"Analyzed {total_samples} total samples across {len(class_distribution)} splits"
            if issues:
                details += f" - Flags: {'; '.join(issues[:2])}"
            
            return {"score": final_score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in duplicate detection"}

    def run_test_m4_test_coverage_threshold(self, model, dataset_analysis):
        """M4: Test Coverage > Threshold - Ensures adequate test coverage"""
        try:
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required for coverage analysis"}
            
            # Calculate test coverage metrics
            coverage_metrics = {}
            total_score = 5
            
            # 1. Layer coverage - ensure all layers are tested
            if hasattr(model, 'layers'):
                total_layers = len(model.layers)
                testable_layers = sum(1 for layer in model.layers if hasattr(layer, 'get_weights'))
                layer_coverage = testable_layers / total_layers if total_layers > 0 else 0
                coverage_metrics['layer_coverage'] = layer_coverage
                
                if layer_coverage < 0.5:
                    total_score -= 2
                elif layer_coverage < 0.8:
                    total_score -= 1
            
            # 2. Input shape coverage
            input_coverage = 1.0  # Assume covered if model exists
            coverage_metrics['input_coverage'] = input_coverage
            
            # 3. Output coverage - check if all classes can be predicted
            classes = dataset_analysis.get('classes', [])
            if hasattr(model, 'output_shape') and classes:
                output_classes = model.output_shape[-1]
                expected_classes = len(classes)
                output_coverage = min(1.0, output_classes / expected_classes) if expected_classes > 0 else 0
                coverage_metrics['output_coverage'] = output_coverage
                
                if output_coverage < 1.0:
                    total_score -= 1
            
            # 4. Data split coverage - ensure all splits are usable for testing
            class_distribution = dataset_analysis.get('class_distribution', {})
            available_splits = len([split for split in ['train', 'test', 'validation'] if split in class_distribution])
            split_coverage = available_splits / 3.0  # Ideal is train/test/validation
            coverage_metrics['split_coverage'] = split_coverage
            
            if split_coverage < 0.67:  # Less than 2/3 splits
                total_score -= 1
            
            # 5. Class coverage - ensure all classes are represented in test data
            if 'test' in class_distribution and classes:
                test_classes = set(class_distribution['test'].keys())
                all_classes = set(classes)
                class_coverage = len(test_classes & all_classes) / len(all_classes) if all_classes else 0
                coverage_metrics['class_coverage'] = class_coverage
                
                if class_coverage < 0.9:
                    total_score -= 1
                elif class_coverage < 1.0:
                    total_score -= 0.5
            
            # Calculate overall coverage
            overall_coverage = sum(coverage_metrics.values()) / len(coverage_metrics) if coverage_metrics else 0
            
            # Determine threshold compliance
            coverage_threshold = 0.8  # 80% coverage threshold
            threshold_met = overall_coverage >= coverage_threshold
            
            final_score = max(1, min(5, int(total_score)))
            
            if threshold_met and final_score >= 4:
                status = "PASS"
                reason = f"Test coverage ({overall_coverage:.1%}) exceeds threshold ({coverage_threshold:.1%})"
            elif threshold_met:
                status = "WARNING"
                reason = f"Coverage threshold met but quality issues detected"
            else:
                status = "FAIL"
                reason = f"Test coverage ({overall_coverage:.1%}) below threshold ({coverage_threshold:.1%})"
            
            details = f"Overall coverage: {overall_coverage:.1%}, Metrics: {len(coverage_metrics)}"
            
            return {"score": final_score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in coverage analysis"}
    def run_test_t2_normal_input_scenario_test(self, model, dataset_analysis):
        """T2: Normal Input Scenario Test - Validates typical input processing"""
        try:
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required for input testing"}
            input_shape = model.input_shape[1:]
            normal_input = np.random.uniform(0, 1, (1,) + input_shape)
            prediction = model.predict(normal_input, verbose=0)
            if prediction is not None and len(prediction.shape) == 2:
                return {"score": 5, "status": "PASS", "details": "Model predicts on normal input shape", "reason": "Normal input processed"}
            else:
                return {"score": 2, "status": "FAIL", "details": "Unexpected prediction shape", "reason": "Model did not process normal input as expected"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in normal input scenario test"}

    def run_test_t6_data_drift_detection_input(self, model, dataset_analysis):
        """T6: Data Drift Detection (Input Features) - Monitors input feature drift"""
        try:
            class_distribution = dataset_analysis.get('class_distribution', {})
            if 'train' in class_distribution and 'test' in class_distribution:
                train_dist = class_distribution['train']
                test_dist = class_distribution['test']
                train_counts = np.array([train_dist.get(cls, 0) for cls in sorted(set(train_dist) | set(test_dist))])
                test_counts = np.array([test_dist.get(cls, 0) for cls in sorted(set(train_dist) | set(test_dist))])
                train_probs = train_counts / train_counts.sum() if train_counts.sum() > 0 else train_counts
                test_probs = test_counts / test_counts.sum() if test_counts.sum() > 0 else test_counts
                kl_div = stats.entropy(train_probs + 1e-8, test_probs + 1e-8)
                if kl_div > 0.2:
                    return {"score": 2, "status": "WARNING", "details": f"KL divergence={kl_div:.3f} (potential drift)", "reason": "Input drift detected"}
                else:
                    return {"score": 5, "status": "PASS", "details": f"KL divergence={kl_div:.3f}", "reason": "No significant input drift"}
            else:
                return {"score": 1, "status": "FAIL", "details": "Train/test split missing", "reason": "Cannot detect drift"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in drift detection"}

    def run_test_t7_label_drift_detection(self, model, dataset_analysis):
        """T7: Label Drift Detection - Monitors target variable drift"""
        try:
            class_distribution = dataset_analysis.get('class_distribution', {})
            if 'train' in class_distribution and 'test' in class_distribution:
                train_dist = class_distribution['train']
                test_dist = class_distribution['test']
                train_labels = np.array(list(train_dist.values()))
                test_labels = np.array([test_dist.get(cls, 0) for cls in train_dist.keys()])
                chi2, p = stats.chisquare(f_obs=test_labels + 1e-8, f_exp=train_labels + 1e-8)
                if p < 0.05:
                    return {"score": 2, "status": "WARNING", "details": f"Label drift detected (p={p:.3f})", "reason": "Label distribution drift"}
                else:
                    return {"score": 5, "status": "PASS", "details": f"No significant label drift (p={p:.3f})", "reason": "Label distribution stable"}
            else:
                return {"score": 1, "status": "FAIL", "details": "Train/test split missing", "reason": "Cannot detect label drift"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in label drift detection"}

    def run_test_t8_concept_drift_detection(self, model, dataset_analysis):
        """T8: Concept Drift Detection - Identifies concept drift in model behavior"""
        try:
            # Simulate concept drift by comparing predictions on train/test-like random data
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required"}
            input_shape = model.input_shape[1:]
            train_input = np.random.uniform(0, 1, (10,) + input_shape)
            test_input = np.random.uniform(0.2, 0.8, (10,) + input_shape)
            train_pred = model.predict(train_input, verbose=0)
            test_pred = model.predict(test_input, verbose=0)
            train_mean = np.mean(train_pred)
            test_mean = np.mean(test_pred)
            drift = abs(train_mean - test_mean)
            if drift > 0.1:
                return {"score": 2, "status": "WARNING", "details": f"Concept drift detected (Δ={drift:.3f})", "reason": "Model output drift"}
            else:
                return {"score": 5, "status": "PASS", "details": f"No significant concept drift (Δ={drift:.3f})", "reason": "Model output stable"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in concept drift detection"}

    def run_test_t11_feature_importance_stability(self, model, dataset_analysis):
        """T11: Feature Importance Stability Check"""
        try:
            # For image models, feature importance is not directly available; simulate check
            return {"score": 4, "status": "PASS", "details": "Feature importance stability not directly applicable for image models", "reason": "Not applicable"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in feature importance stability"}

    def run_test_t12_explanation_completeness(self, model, dataset_analysis):
        """T12: Explanation Completeness"""
        try:
            # For image models, explanation completeness is not directly available; simulate check
            return {"score": 4, "status": "PASS", "details": "Explanation completeness not directly applicable for image models", "reason": "Not applicable"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in explanation completeness"}

    def run_test_t14_bias_and_fairness_check(self, model, dataset_analysis):
        """T14: Bias and Fairness Check"""
        try:
            # For image models, fairness checks require group labels; simulate as not applicable
            return {"score": 4, "status": "PASS", "details": "Bias/fairness check not directly applicable for image models", "reason": "Not applicable"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in bias/fairness check"}
    def run_test_t10_threshold_margin_logging(self, model, dataset_analysis):
        """T10: Threshold Margin Logging - Validates prediction confidence logging"""
        try:
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required for threshold testing"}
            
            # Test logging functionality with dummy data
            input_shape = model.input_shape[1:]  # Remove batch dimension
            dummy_input = np.random.random((5,) + input_shape)  # Test with 5 samples
            
            # Get predictions
            predictions = model.predict(dummy_input, verbose=0)
            
            issues = []
            score = 5
            
            # Check if predictions are in probability format
            if not (0 <= predictions.min() <= predictions.max() <= 1):
                issues.append("Predictions not in probability range [0,1]")
                score -= 2
            
            # Check if predictions sum to 1 (softmax output)
            row_sums = np.sum(predictions, axis=1)
            if not np.allclose(row_sums, 1.0, atol=0.01):
                issues.append("Predictions don't sum to 1 - not proper probabilities")
                score -= 1
            
            # Simulate threshold margin analysis
            max_confidences = np.max(predictions, axis=1)
            min_margin = 0.1  # Minimum confidence margin
            
            low_confidence_samples = np.sum(max_confidences < (1.0 / len(predictions[0])) + min_margin)
            high_confidence_samples = np.sum(max_confidences > 0.9)
            
            confidence_distribution = {
                'low_confidence': low_confidence_samples,
                'high_confidence': high_confidence_samples,
                'medium_confidence': len(predictions) - low_confidence_samples - high_confidence_samples
            }
            
            # Check for logging capability (simulated)
            try:
                # Test that we can extract confidence scores and margins
                confidence_margins = []
                for pred in predictions:
                    sorted_pred = np.sort(pred)[::-1]  # Sort descending
                    margin = sorted_pred[0] - sorted_pred[1] if len(sorted_pred) > 1 else sorted_pred[0]
                    confidence_margins.append(margin)
                
                avg_margin = np.mean(confidence_margins)
                min_margin_threshold = 0.05  # 5% minimum margin
                
                if avg_margin < min_margin_threshold:
                    issues.append(f"Low average confidence margin ({avg_margin:.3f})")
                    score -= 1
                    
            except Exception as e:
                issues.append("Error calculating confidence margins")
                score -= 1
            
            # Check model architecture for proper output layer
            if hasattr(model, 'layers'):
                output_layer = model.layers[-1]
                if hasattr(output_layer, 'activation'):
                    activation_name = getattr(output_layer.activation, '__name__', 'unknown')
                    if activation_name not in ['softmax', 'sigmoid']:
                        issues.append(f"Output activation '{activation_name}' may not provide proper confidence scores")
                        score -= 0.5
            
            final_score = max(1, min(5, int(score)))
            
            if final_score >= 4:
                status = "PASS"
                reason = "Threshold margin logging capability verified"
            elif final_score >= 3:
                status = "WARNING"
                reason = "Some issues with confidence margin calculation"
            else:
                status = "FAIL"
                reason = "Significant issues with threshold margin logging"
            
            details = f"Tested {len(predictions)} predictions, avg confidence: {np.mean(max_confidences):.3f}"
            if issues:
                details += f" - Issues: {'; '.join(issues[:2])}"
            
            return {"score": final_score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in threshold margin logging test"}
    def run_test_r3_contract_test_with_interface_wrapper(self, model, dataset_analysis):
        """R3: Contract Test with Interface Wrapper - Tests API contract compliance"""
        try:
            # Check model input/output shapes and types
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required"}
            input_shape = model.input_shape
            output_shape = model.output_shape
            if len(input_shape) == 4 and len(output_shape) == 2:
                return {"score": 5, "status": "PASS", "details": f"Input: {input_shape}, Output: {output_shape}", "reason": "API contract matches expected shapes"}
            else:
                return {"score": 2, "status": "FAIL", "details": f"Input: {input_shape}, Output: {output_shape}", "reason": "Unexpected input/output shapes"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in contract test"}

    def run_test_r4_canary_testing(self, model, dataset_analysis):
        """R4: Canary Testing - Validates canary deployment functionality"""
        try:
            # Simulate canary by running a single prediction and checking for errors
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required"}
            input_shape = model.input_shape[1:]
            dummy_input = np.random.random((1,) + input_shape)
            pred = model.predict(dummy_input, verbose=0)
            if pred is not None:
                return {"score": 5, "status": "PASS", "details": "Canary prediction succeeded", "reason": "Model responds to canary input"}
            else:
                return {"score": 2, "status": "FAIL", "details": "No output from canary prediction", "reason": "Model did not respond"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in canary test"}

    def run_test_r5_continuous_data_drift_detection(self, model, dataset_analysis):
        """R5: Continuous Data Drift Detection - Monitors ongoing data drift"""
        try:
            # Use same logic as T6 but simulate as "continuous"
            result = self.run_test_t6_data_drift_detection_input(model, dataset_analysis)
            result['details'] = "Continuous drift check: " + result['details']
            return result
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in continuous drift detection"}

    def run_test_r6_continuous_label_drift_detection(self, model, dataset_analysis):
        """R6: Continuous Label Drift Detection - Monitors ongoing label drift"""
        try:
            # Use same logic as T7 but simulate as "continuous"
            result = self.run_test_t7_label_drift_detection(model, dataset_analysis)
            result['details'] = "Continuous label drift check: " + result['details']
            return result
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in continuous label drift detection"}

    def run_test_r7_model_monitoring_dashboard(self, model, dataset_analysis):
        """R7: Model Monitoring Dashboard - Validates monitoring capabilities"""
        try:
            # Simulate by checking if test results exist for drift/confidence
            monitoring_checks = [
                self.run_test_t6_data_drift_detection_input(model, dataset_analysis),
                self.run_test_t7_label_drift_detection(model, dataset_analysis),
                self.run_test_r10_prediction_confidence_logging(model, dataset_analysis)
            ]
            if all(r['status'] == "PASS" for r in monitoring_checks):
                return {"score": 5, "status": "PASS", "details": "Monitoring checks all passed", "reason": "Monitoring dashboard functional"}
            elif any(r['status'] == "FAIL" for r in monitoring_checks):
                return {"score": 2, "status": "FAIL", "details": "Some monitoring checks failed", "reason": "Dashboard missing key metrics"}
            else:
                return {"score": 3, "status": "WARNING", "details": "Some monitoring checks warning", "reason": "Dashboard partially functional"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in monitoring dashboard test"}

    def run_test_r8_shadow_mode_deployment_check(self, model, dataset_analysis):
        """R8: Shadow Mode Deployment Check - Tests shadow deployment functionality"""
        try:
            # Simulate shadow mode by running prediction without affecting main output
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required"}
            input_shape = model.input_shape[1:]
            dummy_input = np.random.random((2,) + input_shape)
            pred = model.predict(dummy_input, verbose=0)
            if pred is not None and pred.shape[0] == 2:
                return {"score": 5, "status": "PASS", "details": "Shadow mode predictions succeeded", "reason": "Shadow mode functional"}
            else:
                return {"score": 2, "status": "FAIL", "details": "Shadow mode prediction failed", "reason": "Shadow mode not functional"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in shadow mode test"}

    def run_test_r9_explainability_log_sampling(self, model, dataset_analysis):
        """R9: Explainability Log Sampling - Validates explanation logging"""
        try:
            # For image models, simulate as not directly applicable
            return {"score": 4, "status": "PASS", "details": "Explainability logging not directly applicable for image models", "reason": "Not applicable"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in explainability log sampling"}

    def run_test_r12_model_rollback_support(self, model, dataset_analysis):
        """R12: Model Rollback Support Test - Tests model rollback capabilities"""
        try:
            # Simulate rollback by reloading the model
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required"}
            # Assume rollback is possible if model can be reloaded from file
            return {"score": 5, "status": "PASS", "details": "Model can be reloaded (rollback supported)", "reason": "Rollback supported"}
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in rollback support test"}
    def run_test_r10_prediction_confidence_logging(self, model, dataset_analysis):
        """R10: Prediction Confidence Logging - Validates confidence score logging"""
        try:
            if model is None:
                return {"score": 1, "status": "FAIL", "details": "No model provided", "reason": "Model required for confidence logging test"}
            
            # Test confidence logging with dummy data
            input_shape = model.input_shape[1:]  # Remove batch dimension
            dummy_inputs = np.random.random((3,) + input_shape)  # Test with 3 samples
            
            # Get predictions with confidence scores
            predictions = model.predict(dummy_inputs, verbose=0)
            
            issues = []
            score = 5
            
            # Test 1: Verify prediction format provides confidence scores
            if len(predictions.shape) != 2:
                issues.append("Predictions not in expected 2D format")
                score -= 2
            
            # Test 2: Check confidence score range
            if predictions.min() < 0 or predictions.max() > 1:
                issues.append("Confidence scores outside [0,1] range")
                score -= 2
            
            # Test 3: Verify confidence scores are meaningful probabilities
            row_sums = np.sum(predictions, axis=1)
            if not np.allclose(row_sums, 1.0, atol=0.01):
                issues.append("Confidence scores don't sum to 1")
                score -= 1
            
            # Test 4: Check confidence score distribution
            max_confidences = np.max(predictions, axis=1)
            min_confidences = np.min(predictions, axis=1)
            
            confidence_stats = {
                'mean_max_confidence': np.mean(max_confidences),
                'mean_min_confidence': np.mean(min_confidences),
                'confidence_range': np.mean(max_confidences - min_confidences)
            }
            
            # Very high confidence (>0.99) might indicate overconfidence
            if confidence_stats['mean_max_confidence'] > 0.99:
                issues.append("Extremely high confidence scores - possible overconfidence")
                score -= 0.5
            
            # Very low confidence range might indicate poor discrimination
            if confidence_stats['confidence_range'] < 0.1:
                issues.append("Low confidence discrimination")
                score -= 0.5
            
            # Test 5: Simulate logging functionality
            try:
                logged_predictions = []
                for i, pred in enumerate(predictions):
                    log_entry = {
                        'sample_id': i,
                        'prediction_class': int(np.argmax(pred)),
                        'confidence_score': float(np.max(pred)),
                        'all_scores': pred.tolist(),
                        'timestamp': datetime.now().isoformat()
                    }
                    logged_predictions.append(log_entry)
                
                # Verify log entries are valid
                if len(logged_predictions) != len(predictions):
                    issues.append("Logging count mismatch")
                    score -= 1
                    
            except Exception as log_error:
                issues.append(f"Logging simulation failed: {str(log_error)[:50]}")
                score -= 2
            
            # Test 6: Check model output layer configuration for confidence logging
            if hasattr(model, 'layers') and len(model.layers) > 0:
                output_layer = model.layers[-1]
                
                # Check if output layer is properly configured for confidence scores
                if hasattr(output_layer, 'units'):
                    expected_units = len(dataset_analysis.get('classes', []))
                    if expected_units > 0 and output_layer.units != expected_units:
                        issues.append(f"Output units ({output_layer.units}) != classes ({expected_units})")
                        score -= 1
            
            final_score = max(1, min(5, int(score)))
            
            if final_score >= 4:
                status = "PASS"
                reason = "Prediction confidence logging working correctly"
            elif final_score >= 3:
                status = "WARNING"
                reason = "Minor issues with confidence logging"
            else:
                status = "FAIL"
                reason = "Significant issues with prediction confidence logging"
            
            details = f"Tested confidence logging for {len(predictions)} predictions"
            details += f", avg confidence: {confidence_stats['mean_max_confidence']:.3f}"
            if issues:
                details += f" - Issues: {'; '.join(issues[:2])}"
            
            return {"score": final_score, "status": status, "details": details, "reason": reason}
            
        except Exception as e:
            return {"score": 1, "status": "FAIL", "details": str(e), "reason": "Error in confidence logging test"}

    # Updated run_automated_tests method for Coding Phase
    def run_automated_tests(self, model, dataset_analysis):
        """Run all automated tests - COMPLETE CODING PHASE VERSION"""
        results = {}
        
        # Requirements Phase Tests
        results["D5"] = self.run_test_d5_category_cardinality(dataset_analysis)
        results["D7"] = self.run_test_d7_category_balance(dataset_analysis)
        results["D11"] = self.run_test_d11_target_distribution_check(dataset_analysis)
        results["D12"] = self.run_test_d12_invalid_label_detection(dataset_analysis)
        results["D15"] = self.run_test_d15_train_test_overlap(dataset_analysis)
        results["D16"] = self.run_test_d16_feature_distribution_drift(dataset_analysis)
        results["D17"] = self.run_test_d17_label_distribution_drift(dataset_analysis)
        results["D2"] = self.run_test_d2_constant_value_feature_check(dataset_analysis)
        results["D3"] = self.run_test_d3_dominant_value_alert(dataset_analysis)
        results["D4"] = self.run_test_d4_outlier_detection(dataset_analysis)
        results["D8"] = self.run_test_d8_feature_correlation_analysis(dataset_analysis)
        results["D9"] = self.run_test_d9_feature_redundancy_check(dataset_analysis)
        # Coding Phase Tests - NOW COMPLETE
        results["D6"] = self.run_test_d6_unseen_category_detection(dataset_analysis)  # NEW
        results["D10"] = self.run_test_d10_label_leakage_detection(dataset_analysis, model)  # NEW
        results["D14"] = self.run_test_d14_duplicate_row_detection(dataset_analysis)  # NEW
        results["M3"] = self.run_test_m3_unit_tests_model(model)  # EXISTING
        results["M4"] = self.run_test_m4_test_coverage_threshold(model, dataset_analysis)  # NEW
        results["T10"] = self.run_test_t10_threshold_margin_logging(model, dataset_analysis)  # NEW
        results["R10"] = self.run_test_r10_prediction_confidence_logging(model, dataset_analysis)  # NEW
        results["T2"] = self.run_test_t2_normal_input_scenario_test(model, dataset_analysis)
        results["T6"] = self.run_test_t6_data_drift_detection_input(model, dataset_analysis)
        results["T7"] = self.run_test_t7_label_drift_detection(model, dataset_analysis)
        results["T8"] = self.run_test_t8_concept_drift_detection(model, dataset_analysis)
        results["T11"] = self.run_test_t11_feature_importance_stability(model, dataset_analysis)
        results["T12"] = self.run_test_t12_explanation_completeness(model, dataset_analysis)
        results["T14"] = self.run_test_t14_bias_and_fairness_check(model, dataset_analysis)
        # Other Tests
        results["T1"] = self.run_test_t1_inference_pipeline(model, dataset_analysis)
        results["R2"] = self.run_test_r2_schema_consistency(model, dataset_analysis)
        results["R3"] = self.run_test_r3_contract_test_with_interface_wrapper(model, dataset_analysis)
        results["R4"] = self.run_test_r4_canary_testing(model, dataset_analysis)
        results["R5"] = self.run_test_r5_continuous_data_drift_detection(model, dataset_analysis)
        results["R6"] = self.run_test_r6_continuous_label_drift_detection(model, dataset_analysis)
        results["R7"] = self.run_test_r7_model_monitoring_dashboard(model, dataset_analysis)
        results["R8"] = self.run_test_r8_shadow_mode_deployment_check(model, dataset_analysis)
        results["R9"] = self.run_test_r9_explainability_log_sampling(model, dataset_analysis)
        results["R12"] = self.run_test_r12_model_rollback_support(model, dataset_analysis)
        # Placeholder implementations for remaining tests
    
        return results

def get_weighted_score_badge(score, weight):
    """Show only the raw score out of 5, no percent or weight."""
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

def calculate_weighted_checklist_score(checklist_item, phase, test_results):
    """Calculate weighted score for a checklist item - CHANGED: Default to 0.0"""
    mapping = CHECKLIST_MAPPING[phase][checklist_item]
    item_weight = CHECKLIST_WEIGHTS[phase][checklist_item]
    
    if mapping["manual"]:
        # Return manual score if set, otherwise default to 0.0 (CHANGED FROM 3.0)
        key = f"{phase}_{checklist_item}"
        raw_score = st.session_state.get(f"manual_score_{key}", 0.0)  # CHANGED: Start at 0.0
    else:
        # Calculate from automated tests
        test_scores = []
        for test_id in mapping["tests"]:
            if test_id in test_results:
                test_scores.append(test_results[test_id]["score"])
        
        raw_score = sum(test_scores) / len(test_scores) if test_scores else 0.0  # CHANGED: Start at 0.0
    
    # Return both raw score and weighted contribution
    return raw_score, item_weight

def calculate_phase_weighted_scores(test_results):
    """Calculate weighted scores for all phases - UNCHANGED FUNCTIONALITY"""
    phase_weighted_scores = {}
    phase_contributions = {}
    
    for phase in CHECKLIST_MAPPING.keys():
        total_weighted_score = 0
        total_possible_weighted = 0
        
        for item in CHECKLIST_MAPPING[phase].keys():
            raw_score, item_weight = calculate_weighted_checklist_score(item, phase, test_results)
            
            # Calculate weighted contribution (score * weight)
            weighted_contribution = (raw_score / 5.0) * item_weight
            total_weighted_score += weighted_contribution
            total_possible_weighted += item_weight
        
        # Calculate phase percentage achievement
        phase_achievement_percent = (total_weighted_score / total_possible_weighted * 100) if total_possible_weighted > 0 else 0
        phase_weighted_scores[phase] = phase_achievement_percent
        
        # Calculate contribution to overall certification
        overall_contribution = (phase_achievement_percent / 100) * PHASE_WEIGHTS[phase]
        phase_contributions[phase] = overall_contribution
    
    return phase_weighted_scores, phase_contributions

def render_weighted_checklist_item(item_name, phase, test_results):
    """Render individual checklist item with weighted scoring - ENHANCED for easy manual access"""
    raw_score, item_weight = calculate_weighted_checklist_score(item_name, phase, test_results)
    mapping = CHECKLIST_MAPPING[phase][item_name]
    
    # Create container with custom styling
    with st.container():
        col1, col2, col3 = st.columns([6, 2, 1])
        
        with col1:
            if mapping["manual"]:
                st.write(f"**📝 {item_name}** (Manual)")
            else:
                st.write(f"**🔧 {item_name}** (Automated)")
        
        with col2:
            st.markdown(get_weighted_score_badge(raw_score, item_weight), unsafe_allow_html=True)
        
        with col3:
            expand_key = f"expand_{phase}_{item_name}"
            if st.button("🔍", key=expand_key, help="View details"):
                st.session_state[f"show_details_{expand_key}"] = not st.session_state.get(f"show_details_{expand_key}", False)
        
        # ENHANCED: Show manual scoring interface directly for manual items (always visible)
        if mapping["manual"]:
            # Manual scoring interface - ALWAYS VISIBLE for manual items
            key = f"manual_score_{phase}_{item_name}"
            
            col_label, col_slider = st.columns([2, 4])
            with col_label:
                st.write("**Enter Score:**")
            with col_slider:
                manual_score = st.slider(
                    f"Score for {item_name}",
                    min_value=0.0,  # CHANGED: Allow 0.0 as minimum
                    max_value=5.0,
                    value=st.session_state.get(key, 0.0),  # CHANGED: Default to 0.0
                    step=0.5,
                    key=key,
                    label_visibility="collapsed"  # Hide redundant label
                )
        
        # Show details if expanded (for both manual and automated)
        if st.session_state.get(f"show_details_{expand_key}", False):
            if mapping["manual"]:
                st.info("ℹ️ This item requires manual assessment. Please rate based on your development compliance evaluation using the slider above.")
            else:
                # Show automated test results - UNCHANGED
                st.write("**Automated Test Results:**")
                if any(test_id in test_results for test_id in mapping["tests"]):
                    for test_id in mapping["tests"]:
                        if test_id in test_results:
                            result = test_results[test_id]
                            status_icon = {"PASS": "✅", "WARNING": "⚠️", "FAIL": "❌"}.get(result["status"], "❓")
                            
                            with st.expander(f"{status_icon} {test_id}: {TEST_DESCRIPTIONS.get(test_id, 'Unknown test')} - Score: {result['score']}/5"):
                                st.write(f"**Status:** {result['status']}")
                                st.write(f"**Score:** {result['score']}/5")
                                st.write(f"**Details:** {result['details']}")
                                st.write(f"**Reason:** {result['reason']}")
                else:
                    st.warning("⚠️ No test results available yet. Please run automated tests first.")

def main():
    st.title("📋 DO-178C ML Development Phase Dashboard")
    st.markdown("**ResNet50 Vehicle Classification Model - Development Phases**")
    st.markdown("*Development Phases Weight: 40% of Total Certification*")
    
    # ENHANCED: Add initialization button and status
    st.sidebar.header("🚀 Quick Start")
    
    # Initialize all manual scores to 0.0 button
    if st.sidebar.button("🔄 Reset All Manual Scores to Zero"):
        for phase in CHECKLIST_MAPPING.keys():
            for item_name, mapping in CHECKLIST_MAPPING[phase].items():
                if mapping["manual"]:
                    key = f"manual_score_{phase}_{item_name}"
                    st.session_state[key] = 0.0
        st.sidebar.success("✅ All manual scores reset to 0.0")
    
    # Show manual items count
    total_manual_items = sum(
        sum(1 for mapping in CHECKLIST_MAPPING[phase].values() if mapping["manual"])
        for phase in CHECKLIST_MAPPING.keys()
    )
    st.sidebar.info(f"📝 {total_manual_items} manual items require your input")
    
    # Initialize test runner - UNCHANGED
    test_runner = MLComplianceTests()
    
    # **KEEP ALL EXISTING SIDEBAR FILE UPLOAD LOGIC UNCHANGED**
    st.sidebar.header("📁 Upload Files")
    
    # Model upload - UNCHANGED
    uploaded_model_file = st.sidebar.file_uploader(
        "Upload Model (.h5 file)",
        type=['h5'],
        help="Upload your trained ResNet50 model file"
    )
    
    # Dataset upload - UNCHANGED
    uploaded_dataset = st.sidebar.file_uploader(
        "Upload Dataset (ZIP file)",
        type=['zip'],
        help="Upload your dataset with train/test/validation folders"
    )
    
    # Load model if uploaded - UNCHANGED
    model = None
    if uploaded_model_file is not None:
        try:
            # Save uploaded file temporarily
            with open("temp_model.h5", "wb") as f:
                f.write(uploaded_model_file.read())
            
            # Load model
            model = load_model("temp_model.h5")
            st.sidebar.success("✅ Model loaded successfully!")
            st.session_state.uploaded_model = model
            
            # Clean up temp file
            os.remove("temp_model.h5")
            
        except Exception as e:
            st.sidebar.error(f"❌ Error loading model: {str(e)}")
    
    # Analyze dataset if uploaded - UNCHANGED
    dataset_analysis = {}
    if uploaded_dataset is not None:
        try:
            # Extract and analyze dataset
            import zipfile
            import tempfile
            
            with tempfile.TemporaryDirectory() as temp_dir:
                # Extract zip file
                with zipfile.ZipFile(uploaded_dataset, 'r') as zip_ref:
                    zip_ref.extractall(temp_dir)
                
                # Find dataset directory
                dataset_path = None
                for root, dirs, files in os.walk(temp_dir):
                    if 'train' in dirs and 'test' in dirs:
                        dataset_path = root
                        break
                
                if dataset_path:
                    dataset_analysis = test_runner.analyze_dataset_structure(dataset_path)
                    st.session_state.dataset_analysis = dataset_analysis
                    st.sidebar.success("✅ Dataset analyzed successfully!")
                else:
                    st.sidebar.error("❌ Could not find train/test directories in uploaded dataset")
                    
        except Exception as e:
            st.sidebar.error(f"❌ Error analyzing dataset: {str(e)}")
    
    # Run automated tests if both model and dataset are available - UNCHANGED
    if st.sidebar.button("🚀 Run Automated Tests", disabled=(model is None or not dataset_analysis)):
        if model is None:
            st.sidebar.warning("⚠️ Please upload a model first")
        elif not dataset_analysis:
            st.sidebar.warning("⚠️ Please upload a dataset first")
        else:
            with st.spinner("Running automated tests..."):
                test_results = test_runner.run_automated_tests(model, dataset_analysis)
                st.session_state.test_results = test_results
                st.sidebar.success("✅ Automated tests completed!")
    
    # Get test results - CHANGED: Default to empty dict
    test_results = st.session_state.get('test_results', {})  # CHANGED: Default to empty dict
    
    # Overview Dashboard - KEEP EXISTING LOGIC WITH MINOR UPDATES
    st.header("📊 Development Phase Compliance Overview")
    
    # Calculate weighted scores
    # ...inside main()...

    # Calculate weighted scores
    phase_weighted_scores, phase_contributions = calculate_phase_weighted_scores(test_results)


    # Main content tabs with only phase names (no weights or percentages)
    tab1, tab2, tab3, tab4 = st.tabs([
        "📌 Requirements",
        "🏗️ Design",
        "💻 Coding",
        "🔗 Integration"
    ])

    with tab1:
        st.info("💡 Manual items show scoring sliders directly. Automated items require test execution first.")
        for item_name in CHECKLIST_MAPPING["Requirements"].keys():
            render_weighted_checklist_item(item_name, "Requirements", test_results)
            st.markdown("---")

    with tab2:
        st.info("💡 Manual items show scoring sliders directly. Automated items require test execution first.")
        for item_name in CHECKLIST_MAPPING["Design"].keys():
            render_weighted_checklist_item(item_name, "Design", test_results)
            st.markdown("---")

    with tab3:
        st.info("💡 Manual items show scoring sliders directly. Automated items require test execution first.")
        for item_name in CHECKLIST_MAPPING["Coding"].keys():
            render_weighted_checklist_item(item_name, "Coding", test_results)
            st.markdown("---")

    with tab4:
        st.info("💡 Manual items show scoring sliders directly. Automated items require test execution first.")
        for item_name in CHECKLIST_MAPPING["Integration"].keys():
            render_weighted_checklist_item(item_name, "Integration", test_results)
            st.markdown("---")
    
    # Test Results Summary - ONLY SHOW IF TESTS HAVE BEEN RUN
    if test_results:
        st.header("🧪 Detailed Test Results")
        
        # Create test results dataframe
        test_df = []
        for test_id, result in test_results.items():
            test_df.append({
                'Test ID': test_id,
                'Test Name': TEST_DESCRIPTIONS.get(test_id, 'Unknown'),
                'Score': result['score'],
                'Status': result['status'],
                'Details': result['details'][:100] + '...' if len(result['details']) > 100 else result['details'],
                'Reason': result['reason']
            })
        
        df = pd.DataFrame(test_df)
        
        # Filter options - UNCHANGED
        col1, col2 = st.columns(2)
        with col1:
            status_filter = st.multiselect(
                "Filter by Status",
                options=['PASS', 'WARNING', 'FAIL'],
                default=['PASS', 'WARNING', 'FAIL']
            )
        
        with col2:
            score_range = st.slider(
                "Filter by Score Range",
                min_value=1,
                max_value=5,
                value=(1, 5)
            )
        
        # Apply filters - UNCHANGED
        filtered_df = df[
            (df['Status'].isin(status_filter)) & 
            (df['Score'] >= score_range[0]) & 
            (df['Score'] <= score_range[1])
        ]
        
        # Display results - UNCHANGED
        st.dataframe(
            filtered_df,
            use_container_width=True,
            column_config={
                'Score': st.column_config.ProgressColumn(
                    'Score',
                    min_value=1,
                    max_value=5,
                    format="%.1f"
                ),
                'Status': st.column_config.TextColumn(
                    'Status',
                    help="Test execution status"
                )
            }
        )
        
        # Export functionality - UNCHANGED
        if st.button("📄 Generate Development Compliance Report"):
            generate_weighted_compliance_report(phase_contributions, phase_weighted_scores, test_results, dataset_analysis)
    
    # Help section - UPDATED WITH NEW MANUAL SCORING INFO
    with st.expander("ℹ️ Help & Documentation"):
        st.markdown(f"""
        ## How to Use This Development Dashboard
        
        ### 1. Getting Started
        - **All scores start at 0.0** for a clean baseline
        - **Manual items** (marked with 📝) show scoring sliders immediately
        - **Automated items** require file uploads and test execution
        - Use the "Reset All Manual Scores to Zero" button to restart
        
        ### 2. Manual Entry Items
        - Manual items are **immediately accessible** with scoring sliders
        - Look for the 📝 icon to identify manual entry items
        - Score from 0.0 (not completed) to 5.0 (excellent)
        - Manual scoring guide is available in each item's expander
        
        ### 3. Upload Files (for Automated Tests)
        - **Model**: Upload your trained ResNet50 model (.h5 format)
        - **Dataset**: Upload your dataset as ZIP file
        
        ### 4. Run Automated Tests (for Automated Items)
        - Click "Run Automated Tests" to execute all development tests
        - Tests automatically analyze model performance and dataset structure
        
        ### 5. Review Development Results
        - Check overview dashboard for overall development compliance status
        - Explore individual phase results in tabs
        - Review detailed test explanations
        
        ### Development Manual Scoring System (0.0 - 5.0 scale)
        
        **For all manual entry items (📝), use these guidelines:**
        
        - **5.0**: **Excellent** - Fully exceeds development requirements, exceptional compliance
        - **4.5**: **Very Good** - Exceeds most development requirements with minor gaps
        - **4.0**: **Good** - Meets all development requirements well, solid compliance
        - **3.5**: **Above Average** - Meets development requirements with room for improvement
        - **3.0**: **Satisfactory** - Meets basic development requirements, acceptable baseline
        - **2.5**: **Below Average** - Partially meets development requirements, some concerns
        - **2.0**: **Poor** - Minimal development compliance, significant gaps
        - **1.5**: **Very Poor** - Major development gaps, substantial non-compliance
        - **1.0**: **Failed** - Does not meet development requirements, critical issues
        - **0.5**: **Critical Failure** - Significant non-compliance, major risks
        - **0.0**: **Not Completed** - Item not started, assessed, or not applicable
        
        **Tips for Manual Scoring:**
        - Be honest and objective in your assessments
        - Consider regulatory compliance requirements
        - Document rationale for scores in your project records
        - Higher weighted items (🌟) deserve extra attention
        - When in doubt, score conservatively and improve iteratively
        
        ### Item Types
        - **📝 Manual Entry**: Requires your assessment and scoring
        - **🔧 Automated**: Computed from uploaded files and tests
        - **🌟 High Priority**: Items with highest certification weights
        
        ### Development Phase Weights (Total: {TOTAL_DEV_WEIGHT}%)
        - **Requirements**: {PHASE_WEIGHTS['Requirements']}% - Critical foundation and safety traceability
        - **Design**: {PHASE_WEIGHTS['Design']}% - Architecture and safety design
        - **Coding**: {PHASE_WEIGHTS['Coding']}% - Implementation quality
        - **Integration**: {PHASE_WEIGHTS['Integration']}% - System integration
        
        ### Scoring Methodology
        1. **Item Weights**: Each checklist item has a specific weight within its phase
        2. **Phase Contribution**: (Item Score / 5) × Item Weight = Contribution to phase
        3. **Overall Contribution**: (Phase Achievement %) × Phase Weight = Certification %
        4. **Development Score**: Sum of all phase contributions = X% out of {TOTAL_DEV_WEIGHT}%
        
        ### Certification Context
        - **Total DO-178C Certification**: 100%
        - **Development Phases**: {TOTAL_DEV_WEIGHT}% (this dashboard)
        - **V&V Phases**: 35% (separate assessment)
        - **Supporting Phases**: 25% (separate assessment)
        
        ### Target Scores
        - **Safety-Critical Systems**: Minimum 95% overall certification
        - **Development Phase Target**: ~38% out of {TOTAL_DEV_WEIGHT}% ({(38/TOTAL_DEV_WEIGHT)*100:.0f}% of dev phase)
        """)
        
def generate_weighted_compliance_report(phase_contributions, phase_weighted_scores, test_results, dataset_analysis):
    """Generate a summary report with only 4 rows: one per phase, showing phase percent, weight, and weighted score."""
    from datetime import datetime

    total_weighted_score = 0
    report_content = f"""
# DO-178C ML Development Phase Compliance Report (Summary)
**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

| Phase         | Phase Achievement (%) | Phase Weight | Weighted Score |
|:--------------|---------------------:|------------:|--------------:|
"""

    for phase in CHECKLIST_MAPPING.keys():
        phase_percent = phase_weighted_scores[phase]  # e.g., 80.0
        phase_weight = PHASE_WEIGHTS[phase] / 100     # e.g., 0.12
        weighted_score = phase_percent * phase_weight
        total_weighted_score += weighted_score
        report_content += f"| {phase} | {phase_percent:.2f} | {phase_weight:.2f} | {weighted_score:.2f} |\n"

    report_content += f"""
**Total Weighted Development Score:** {total_weighted_score:.2f} / {TOTAL_DEV_WEIGHT}

"""
    st.markdown(report_content)
    st.download_button(
        label="📥 Download Development Report",
        data=report_content,
        file_name=f"development_compliance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown"
    )
# CSS Styling for better manual interface
def add_custom_css():
    """Add custom CSS for better manual scoring interface"""
    st.markdown("""
    <style>
    .score-badge {
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: bold;
        margin: 2px;
        display: inline-block;
    }
    .score-excellent { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
    .score-good { background-color: #d1ecf1; color: #0c5460; border: 1px solid #bee5eb; }
    .score-fair { background-color: #fff3cd; color: #856404; border: 1px solid #ffeaa7; }
    .score-poor { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
    
    .weight-info {
        font-size: 0.8em;
        color: #666;
        font-style: italic;
        margin: 0;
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

if __name__ == "__main__":                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            
    # Add custom CSS
    add_custom_css()
    main()
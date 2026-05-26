// ===== Configuration =====
const API_BASE_URL = 'http://localhost:8000';

// ===== DOM Elements =====
const predictionForm = document.getElementById('predictionForm');
const resultsSection = document.getElementById('resultsSection');
const loadingState = document.getElementById('loadingState');
const resultCard = document.getElementById('resultCard');
const errorCard = document.getElementById('errorCard');
const predictedPerformance = document.getElementById('predictedPerformance');
const confidenceValue = document.getElementById('confidenceValue');
const probabilityBars = document.getElementById('probabilityBars');
const errorMessage = document.getElementById('errorMessage');

// ===== Prediction Form =====
predictionForm?.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    // Show results section
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
    
    // Get form values
    const formData = {
        age: parseInt(document.getElementById('age').value),
        gender: document.getElementById('gender').value,
        city_type: document.getElementById('city_type').value,
        study_hours_per_day: parseFloat(document.getElementById('study_hours_per_day').value),
        deep_work_sessions: parseInt(document.getElementById('deep_work_sessions').value),
        assignment_completion_rate: parseFloat(document.getElementById('assignment_completion_rate').value),
        attendance_percentage: parseFloat(document.getElementById('attendance_percentage').value),
        social_media_hours: parseFloat(document.getElementById('social_media_hours').value),
        doomscrolling_before_sleep: parseInt(document.getElementById('doomscrolling_before_sleep').value),
        notification_distractions: parseInt(document.getElementById('notification_distractions').value),
        ai_tool_usage_hours: parseFloat(document.getElementById('ai_tool_usage_hours').value),
        gaming_hours: parseFloat(document.getElementById('gaming_hours').value),
        stress_level: parseInt(document.getElementById('stress_level').value),
        motivation_level: parseInt(document.getElementById('motivation_level').value),
        focus_score: parseFloat(document.getElementById('focus_score').value),
        procrastination_index: parseInt(document.getElementById('procrastination_index').value),
        mental_state: document.getElementById('mental_state').value,
        sleep_hours: parseFloat(document.getElementById('sleep_hours').value),
        caffeine_intake: parseInt(document.getElementById('caffeine_intake').value),
        physical_activity_hours: parseFloat(document.getElementById('physical_activity_hours').value),
        burnout_risk: parseInt(document.getElementById('burnout_risk').value),
        consistency_score: parseInt(document.getElementById('consistency_score').value),
        learning_style: document.getElementById('learning_style').value,
        career_goal: document.getElementById('career_goal').value
    };
    
    // Show loading state
    showLoading();
    
    try {
        // Make API request
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(formData)
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        
        // Check for error in response
        if (data.error) {
            throw new Error(data.error);
        }
        
        // Show result
        showResult(data);
        
    } catch (error) {
        console.error('Prediction error:', error);
        showError(
            error.message.includes('Failed to fetch') 
                ? 'Unable to connect to the API. Please ensure the FastAPI server is running on http://localhost:8000'
                : `Error: ${error.message}`
        );
    }
});

// Reset form
predictionForm?.addEventListener('reset', () => {
    hideAllStates();
    resultsSection.style.display = 'none';
});

// ===== Display Functions =====
function showLoading() {
    hideAllStates();
    resultsSection.style.display = 'block';
    loadingState.style.display = 'block';
}

function showResult(data) {
    hideAllStates();
    resultsSection.style.display = 'block';
    
    // Format performance category
    const performance = data.predicted_performance;
    predictedPerformance.textContent = performance;
    predictedPerformance.className = `result-value performance-${performance.toLowerCase()}`;
    
    // Display confidence
    confidenceValue.textContent = `${data.prediction_confidence}%`;
    
    // Display probability bars
    displayProbabilities(data.probabilities);
    
    // Show result card
    resultCard.style.display = 'block';
}

function showError(message) {
    hideAllStates();
    resultsSection.style.display = 'block';
    errorMessage.textContent = message;
    errorCard.style.display = 'block';
}

function hideAllStates() {
    loadingState.style.display = 'none';
    resultCard.style.display = 'none';
    errorCard.style.display = 'none';
}

function displayProbabilities(probabilities) {
    probabilityBars.innerHTML = '';
    
    // Define colors for each performance level
    const colors = {
        'high': 'linear-gradient(90deg, #10b981, #059669)',
        'medium': 'linear-gradient(90deg, #f59e0b, #d97706)',
        'low': 'linear-gradient(90deg, #ef4444, #dc2626)'
    };
    
    // Sort probabilities by value (descending)
    const sortedProbs = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
    
    sortedProbs.forEach(([category, probability]) => {
        const probabilityItem = document.createElement('div');
        probabilityItem.className = 'probability-item';
        
        const label = document.createElement('div');
        label.className = 'probability-label';
        label.innerHTML = `
            <span>${category}</span>
            <span>${probability}%</span>
        `;
        
        const bar = document.createElement('div');
        bar.className = 'probability-bar';
        
        const fill = document.createElement('div');
        fill.className = 'probability-fill';
        fill.style.width = '0%';
        fill.style.background = colors[category.toLowerCase()] || 'linear-gradient(90deg, #6b7280, #4b5563)';
        
        bar.appendChild(fill);
        probabilityItem.appendChild(label);
        probabilityItem.appendChild(bar);
        probabilityBars.appendChild(probabilityItem);
        
        // Animate the bar
        setTimeout(() => {
            fill.style.width = `${probability}%`;
        }, 100);
    });
}

// ===== Load Model Accuracy =====
async function loadModelAccuracy() {
    try {
        const response = await fetch(`${API_BASE_URL}/model-info`);
        const data = await response.json();
        console.log('Model Info:', data);
    } catch (error) {
        console.log('Could not load model info:', error);
    }
}

// ===== Initialize =====
document.addEventListener('DOMContentLoaded', () => {
    loadModelAccuracy();
});

// ===== Console Welcome Message =====
console.log('%c🎓 Student Performance Prediction System', 'color: #2563eb; font-size: 20px; font-weight: bold;');
console.log('%cBuilt with FastAPI and SVM (RBF Kernel) - 71.5% Accuracy', 'color: #10b981; font-size: 14px;');
console.log('%cFinal Assessment Project 2024', 'color: #6b7280; font-size: 12px;');

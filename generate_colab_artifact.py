import os

def generate():
    with open('pipeline.py', 'r', encoding='utf-8') as f:
        pipeline = f.read()
    with open('dashboard.py', 'r', encoding='utf-8') as f:
        dashboard = f.read()

    output = f"""```python
# === 1. CREATE PIPELINE SCRIPT ===
%%writefile pipeline.py
{pipeline}

# === 2. CREATE DASHBOARD SCRIPT ===
%%writefile dashboard.py
{dashboard}

# === 3. LAUNCH APP ===
!pip install -q streamlit shap pywavelets neurokit2 kneed
!npm install localtunnel
!echo "Tunnel Password for Guide:"
!curl ipv4.icanhazip.com
!streamlit run dashboard.py & npx localtunnel --port 8501
```
"""
    
    with open(r'C:\Users\S\.gemini\antigravity\brain\72dc0aef-82bf-4688-a22d-d0aff852ab8b\colab_dashboard_cell.md', 'w', encoding='utf-8') as f:
        f.write(output)

if __name__ == "__main__":
    generate()

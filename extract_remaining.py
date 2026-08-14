import json

def extract():
    with open('downloaded_notebook.ipynb', 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    found = False
    with open('remaining.py', 'w', encoding='utf-8') as out:
        for cell in nb.get('cells', []):
            if 'WvnHJs-Vnv2D' in cell.get('metadata', {}).get('id', ''):
                found = True
            
            if found:
                out.write(''.join(cell.get('source', [])))
                out.write('\n\n# --- NEXT CELL ---\n\n')

if __name__ == '__main__':
    extract()

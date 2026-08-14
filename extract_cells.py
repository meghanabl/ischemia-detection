import json
import sys

def main():
    try:
        with open('downloaded_notebook.ipynb', 'r', encoding='utf-8') as f:
            nb = json.load(f)
            
        found = False
        with open('cell_output.md', 'w', encoding='utf-8') as out:
            for cell in nb.get('cells', []):
                # Start writing once we hit the target cell
                if 'WvnHJs-Vnv2D' in cell.get('metadata', {}).get('id', ''):
                    found = True
                    
                if found:
                    source = ''.join(cell.get('source', []))
                    out.write(source + '\n\n')
                    # We can break if we reach the next section or just output all remaining cells
                    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    main()

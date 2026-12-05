import os

# 定義要打包的副檔名
VALID_EXTENSIONS = ['.py', '.json', '.yaml', '.yml']
# 排除不需要的垃圾資料夾
EXCLUDE_DIRS = ['__pycache__', '.git', '.vscode', '.venv', 'env']
OUTPUT_FILE = "all_project_context.txt"

def pack_all():
    count = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:
        # 遍歷當前專案目錄下的所有檔案
        for root, dirs, files in os.walk("."):
            # 過濾排除目錄
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in VALID_EXTENSIONS and file != OUTPUT_FILE and file != "pack_project.py":
                    file_path = os.path.join(root, file)
                    try:
                        outfile.write(f"\n\n{'='*30}\n")
                        outfile.write(f"FILE_PATH: {file_path}\n")
                        outfile.write(f"{'='*30}\n\n")
                        with open(file_path, "r", encoding="utf-8") as infile:
                            outfile.write(infile.read())
                        count += 1
                    except Exception as e:
                        print(f"無法讀取檔案 {file_path}: {e}")
                        
    print(f"【架構師回報】成功！已將整個專案中共 {count} 個檔案，完全打包至 {OUTPUT_FILE}！")

if __name__ == "__main__":
    pack_all()

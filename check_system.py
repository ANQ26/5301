"""
综合检查和修复脚本
检查所有Python文件的语法、导入和完整性
"""

import ast
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def check_python_syntax(file_path: str) -> tuple:
    """检查Python文件语法"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        ast.parse(content)
        return True, "Syntax OK"
    except SyntaxError as e:
        return False, f"Syntax Error: {e}"
    except Exception as e:
        return False, f"Error: {e}"


def check_imports(file_path: str) -> tuple:
    """检查文件的导入语句"""
    issues = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        lines = content.split('\n')
        for i, line in enumerate(lines, 1):
            if 'sys.path.insert' in line and '..' in line:
                issues.append(f"Line {i}: Potential path issue - {line.strip()}")
        
        return True, "Imports OK" if not issues else (False, "\n".join(issues))
    except Exception as e:
        return False, f"Error checking imports: {e}"


def scan_and_check(directory: str) -> dict:
    """扫描目录并检查所有Python文件"""
    results = {
        'total': 0,
        'passed': 0,
        'failed': 0,
        'issues': [],
        'details': {}
    }
    
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['__pycache__', 'venv', 'env']]
        
        for file in files:
            if file.endswith('.py'):
                file_path = os.path.join(root, file)
                results['total'] += 1
                
                syntax_ok, syntax_msg = check_python_syntax(file_path)
                import_ok, import_msg = check_imports(file_path)
                
                results['details'][file_path] = {
                    'syntax': {'ok': syntax_ok, 'message': syntax_msg},
                    'imports': {'ok': import_ok, 'message': import_msg}
                }
                
                if syntax_ok and import_ok:
                    results['passed'] += 1
                else:
                    results['failed'] += 1
                    if not syntax_ok:
                        results['issues'].append(f"{file_path}: {syntax_msg}")
                    if not import_ok and import_ok is not True:
                        results['issues'].append(f"{file_path}: {import_msg}")
    
    return results


def print_report(results: dict):
    """打印检查报告"""
    print("=" * 70)
    print("代码检查报告")
    print("=" * 70)
    print(f"\n总计文件: {results['total']}")
    print(f"通过: {results['passed']}")
    print(f"失败: {results['failed']}")
    
    if results['issues']:
        print("\n" + "=" * 70)
        print("发现的问题:")
        print("=" * 70)
        for i, issue in enumerate(results['issues'], 1):
            print(f"\n{i}. {issue}")
    else:
        print("\n" + "=" * 70)
        print("✓ 所有文件语法检查通过!")
        print("=" * 70)


def test_basic_imports():
    """测试基本模块导入"""
    print("\n" + "=" * 70)
    print("测试基本模块导入")
    print("=" * 70)
    
    test_modules = [
        'config',
        'utils.logger',
        'utils.metrics',
        'utils.data_utils',
    ]
    
    results = {}
    for module_name in test_modules:
        try:
            __import__(module_name)
            results[module_name] = "✓ OK"
            print(f"  ✓ {module_name}")
        except Exception as e:
            results[module_name] = f"✗ Failed: {e}"
            print(f"  ✗ {module_name}: {e}")
            traceback.print_exc()
    
    return results


def main():
    project_dir = Path(__file__).parent
    
    print(f"项目目录: {project_dir}")
    
    results = scan_and_check(str(project_dir))
    print_report(results)
    
    test_basic_imports()
    
    if results['failed'] > 0:
        print("\n\n建议修复上述问题后再运行系统。")
        return 1
    else:
        print("\n\n✓ 基本检查通过，可以继续完善系统。")
        return 0


if __name__ == '__main__':
    sys.exit(main())

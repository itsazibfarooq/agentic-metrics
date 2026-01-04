import json
import subprocess
from typing import Any, Dict

def get_git_info() -> Dict[str, str]:
    """Get git repository information."""
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL).decode('utf-8').strip()
        remote_url = subprocess.check_output(['git', 'config', '--get', 'remote.origin.url'], stderr=subprocess.DEVNULL).decode('utf-8').strip()
        branch = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], stderr=subprocess.DEVNULL).decode('utf-8').strip()
        commit_time = subprocess.check_output(['git', 'show', '-s', '--format=%ci', 'HEAD'], stderr=subprocess.DEVNULL).decode('utf-8').strip()
        
        repo_base = remote_url.replace('.git', '').replace('git@github.com:', 'https://github.com/')
        commit_url = f"{repo_base}/tree/{commit}"

        return {
            'commit': commit,
            'repository_url': remote_url,
            'branch': branch,
            'commit_timestamp': commit_time,
            'commit_url': commit_url
        }
    except subprocess.SubprocessError:
        return {'error': "Failed to get git information"}

def make_json_serializable(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    elif isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    elif hasattr(obj, '__dict__'):
        return make_json_serializable(obj.__dict__)
    else:
        return str(obj)

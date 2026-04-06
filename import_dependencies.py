from pathlib import Path,PurePath
import os
import shutil
import errno, stat
import re
import importlib.util
from loguru import logger

def handleRemoveReadonly(func, path, exc):
  excvalue = exc[1]
  if func in (os.rmdir, os.remove) and excvalue.errno == errno.EACCES:
      os.chmod(path, stat.S_IRWXU| stat.S_IRWXG| stat.S_IRWXO) # 0777
      func(path)
  else:
      raise

def get_packages(dests,packages_depends,local_depends_path):
    logger.info(f"importing {len(packages_depends)} local dependencies")
    for ds in dests:
        logger.info(f"dest->{ds}:")
        for deps in packages_depends:
            dest=f"{ds}/{deps[0]}/"
            clean_folder(dest)
            top_dir=f"{local_depends_path}/{deps[0]}"
            sub_dir=deps[1]
            if deps[1]=="latest":
                subdirectories = [PurePath(x).name for x in Path(top_dir).iterdir() if x.is_dir()]
                sub_dir=max(subdirectories, key=break_version)
            dir=f"{top_dir}/{sub_dir}"
            
            
            shutil.copytree(dir, dest, dirs_exist_ok=True)
            logger.info(f"{dir}->{dest}({deps})")

def load_function_from_module(module_path, function_name):
    spec = importlib.util.spec_from_file_location("module", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function_name)

def break_version(version):
    major, minor, micro = re.search('(\d+)\.(\d+)\.(\d+)', version).groups()
    return int(major), int(minor), int(micro)

def clean_folder(path):
    os.makedirs(path, exist_ok=True)
    shutil.rmtree(path, ignore_errors=False, onerror=handleRemoveReadonly)
    os.makedirs(path, exist_ok=True)

def stamp_version(file_path, name,version,types=["py"]):
    stamp=top_comment(name,version,pad=20)
    for path, subdirs, files in os.walk(file_path):
        for name in files:
            f=os.path.join(path, name).lower()
            if f.split('.')[-1] in types:
                try:
                    with open(f, 'r+', encoding="utf8") as o_file:
                        content = o_file.read()
                        o_file.seek(0, 0)
                        for l in stamp:
                            o_file.writelines(l + '\n')
                        o_file.writelines('\n'+content)
                except Exception as e:
                    logger.error(f"failed to stamp file: {f}")
                    logger.error(e)

#write version in py files
def top_comment(name,version,pad=20):
    title=f" {name} ({version}) "
    hash="#"*2*pad+"#"*len(title)
    return [hash,"#"*pad+title+"#"*pad,hash]

if __name__ == "__main__":
    get_packages()
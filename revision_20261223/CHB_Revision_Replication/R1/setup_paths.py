from pathlib import Path
import os,sys
out=Path(__file__).resolve().parent
base=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(base/'scripts'))
os.environ['CPST_BASE_DIR']=str(base/'data')
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'

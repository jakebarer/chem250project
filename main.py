import pyscf
import hf
#h2o
# mol = pyscf.gto.M(atom='O 0 0 0; H 0 -0.7575 0.5865; H 0 0.7575 0.5865',basis='sto3g',unit='Angstrom')
#HeH+
mol = pyscf.gto.M(atom='He 0 0 0; H 0 0 0.772',basis='sto3g',charge=1,spin=0,unit='Angstrom')
print(hf.SCF(mol=mol))
import numpy as np
import pyscf
import scipy
# electron integrals for h2o
#mol = pyscf.gto.M(atom='O 0 0 0; H 0 -0.7575 0.5865; H 0 0.7575 0.5865',basis='sto3g',unit='Angstrom')
# for HeH+
# mol = pyscf.gto.M(atom='He 0 0 0; H 0 0 0.772',basis='sto3g',charge=1,spin=0,unit='Angstrom')
#h1e = mol.intor_symmetric('int1e_kin') + mol.intor_symmetric('int1e_nuc')
#h2e = mol.intor('int2e_sph')
#overlap = mol.intor_symmetric('int1e_ovlp')
#dim = h1e.shape[0]
#n_occ = mol.nelectron // 2
#print(hcore_ao.shape, eri_4fold_ao.shape)

def get_J_qp(gamma,V,q,p, dim):
    J_qp = 0.0
    for r in range(dim):
        for s in range(dim):
            J_qp += gamma[s][r] * V[q][p][r][s]
    return J_qp

def get_J(gamma,V, dim):
    J = np.zeros((dim,dim))
    for q in range(dim):
        for p in range(q+1):
            J[q][p] = get_J_qp(gamma,V,q,p,dim)
    J = J + J.T - np.diag(np.diag(J))
    return J

def get_K_qp(gamma,V,q,p,dim):
    K_qp = 0.0
    for r in range(dim):
        for s in range(dim):
            K_qp += gamma[s][r] * V[q][r][s][p]
    return K_qp

def get_K(gamma,V,dim):
    K = np.zeros((dim,dim))
    for q in range(dim):
        for p in range(q+1):
            K[q][p] = get_K_qp(gamma,V,q,p,dim)
    K = K + K.T - np.diag(np.diag(K))
    return K

def HF_energy(gamma, H, V,dim):
    en = 0.0
    for p in range(dim):
        for q in range(dim):
            J_pq = get_J_qp(gamma,V,p,q,dim)
            K_pq = get_K_qp(gamma,V,p,q,dim)
            en += gamma[q][p] * (2 * H[p][q] + 2 * J_pq - K_pq)
    return en

def DIIS(Fs, Es):
    n = len(Fs)
    B = -np.ones((n+1,n+1))
    B[n][n]=0.0
    for i in range(n):
        for j in range(n):
            B[i][j] = np.vdot(Es[i],Es[j])
    rhs = np.zeros(n+1)
    rhs[n] = -1.0
    Cs = np.linalg.lstsq(B,rhs)[0][:n]
    F = sum(c*f for c,f in zip(Cs,Fs))
    return F
def SCF(mol, iters=100, tol=1e-8, diis=True):
    h1e = mol.intor_symmetric('int1e_kin') + mol.intor_symmetric('int1e_nuc')
    h2e = mol.intor('int2e_sph')
    overlap = mol.intor_symmetric('int1e_ovlp')
    dim = h1e.shape[0]
    n_occ = mol.nelectron // 2
    # initial guess/precompute h, S, V in AO basis, do first iteration
    gamma = np.zeros_like(h1e) #start with 0s
    H=h1e.copy()
    S=overlap.copy()
    V=h2e.copy()
    Fs = []
    Es = []
    en = HF_energy(gamma, H, V,dim)
    F = H + 2 * get_J(gamma,V,dim) -get_K(gamma,V,dim)
    E, C = scipy.linalg.eigh(F,S)
    # record old energy, update density before starting loop
    C_occ = C[:, :n_occ]
    gamma=C_occ@C_occ.conj().T
    old_en = en
    iter_num = 1
    # scf loop
    while iter_num <= iters:
        en = HF_energy(gamma,H,V,dim)
        # exit here if converged, else update fock/rediagonalize
        if np.abs(en - old_en) <= tol:
            print(f"iter #: {iter_num}")
            return en  + mol.energy_nuc()# more robust return/print statement later but total energy should suffice for now
        F = H + 2 * get_J(gamma,V,dim) -get_K(gamma,V,dim)
        if diis:
            err =  F @ gamma @ S - S @ gamma @ F  
            Fs.append(F)
            Es.append(err)
            F = DIIS(Fs,Es)
        E, C = scipy.linalg.eigh(F,S)
        C_occ = C[:, :n_occ]
        gamma=C_occ@C_occ.conj().T
        old_en = en
        iter_num += 1
    print(f"not converged")
    return en + mol.energy_nuc()

'''def SCF_DIIS(mol, iters=100, tol=1e-8): # keep max amount of guesses?
    # initial guess/precompute h, S, V in AO basis, do first iteration
    h1e = mol.intor_symmetric('int1e_kin') + mol.intor_symmetric('int1e_nuc')
    h2e = mol.intor('int2e_sph')
    overlap = mol.intor_symmetric('int1e_ovlp')
    dim = h1e.shape[0]
    n_occ = mol.nelectron // 2
    H=h1e.copy()
    S=overlap.copy()
    V=h2e.copy()
    gamma = np.zeros_like(H) #start with 0s
    Fs = []
    Es = []
    en = HF_energy(gamma, H, V)
    F = H + 2 * get_J(gamma,V) -get_K(gamma,V)
    err = F @ gamma @ S - S @ gamma @ F
    # Fs.append(F)
    # Es.append(err)
    # get rid of this first guess since gamma = 0, gives exact 0 err so diis will converge instantly
    E, C = scipy.linalg.eigh(F,S)
    # record old energy, update density before starting loop
    C_occ = C[:, :n_occ]
    gamma=C_occ@C_occ.conj().T
    old_en = en
    iter_num = 1
    # scf loop
    while iter_num <= iters:
        en = HF_energy(gamma,H,V)
        F = H + 2 * get_J(gamma,V) -get_K(gamma,V)
        err = F @ gamma @ S - S @ gamma @ F
        # exit here if converged, else update fock/rediagonalize
        if np.abs(en - old_en) <= tol and np.linalg.norm(err) <= 1e-6:
            print(f"iter #: {iter_num}")
            return en  + mol.energy_nuc()# more robust return/print statement later but total energy should suffice for now
        Fs.append(F)
        Es.append(err)
        F = DIIS(Fs,Es)
        
        E, C = scipy.linalg.eigh(F,S)
        C_occ = C[:, :n_occ]
        gamma=C_occ@C_occ.conj().T
        old_en = en
        iter_num += 1
    print(f"not converged")
    return en + mol.energy_nuc()'''

'''print("DIIS:")    
print(SCF(mol=mol))
print("no DIIS")
print(SCF(mol=mol,diis=False))'''

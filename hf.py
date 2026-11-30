import numpy as np
import pyscf
import scipy
# electron integrals for h2o
mol_h2o = pyscf.gto.M(atom = 'O 0 0 0; H 0 1 0; H 0 0 1', basis = 'sto3g')
h1e = mol_h2o.intor_symmetric('int1e_kin') + mol_h2o.intor_symmetric('int1e_nuc')
h2e = mol_h2o.intor('int2e_sph')
overlap = mol_h2o.intor_symmetric('int1e_ovlp')
dim = h1e.shape[0]
n_occ = mol_h2o.nelectron // 2
#print(hcore_ao.shape, eri_4fold_ao.shape)

def get_J_qp(gamma,V,q,p):
    J_qp = 0.0
    for r in range(dim):
        for s in range(dim):
            J_qp += gamma[s][r] * V[q][p][r][s]
    return J_qp

def get_J(gamma,V):
    J = np.zeros(h1e.shape)
    for q in range(dim):
        for p in range(q+1):
            J[q][p] = get_J_qp(gamma,V,q,p)
    J = J + J.T - np.diag(np.diag(J))
    return J

def get_K_qp(gamma,V,q,p):
    K_qp = 0.0
    for r in range(dim):
        for s in range(dim):
            K_qp += gamma[s][r] * V[q][r][s][p]
    return K_qp

def get_K(gamma,V):
    K = np.zeros(h1e.shape)
    for q in range(dim):
        for p in range(q+1):
            K[q][p] = get_K_qp(gamma,V,q,p)
    K = K + K.T - np.diag(np.diag(K))
    return K

def HF_energy(gamma, H, V):
    en = 0.0
    for p in range(dim):
        for q in range(dim):
            J_pq = get_J_qp(gamma,V,p,q)
            K_pq = get_K_qp(gamma,V,p,q)
            en += gamma[q][p] * (2 * H[p][q] + 2 * J_pq - K_pq)
    return en


def SCF(iters=100, tol=1e-8):
    # initial guess/precompute h, S, V in AO basis, do first iteration
    gamma = np.eye(dim) #start with identity
    H=h1e.copy()
    S=overlap.copy()
    V=h2e.copy()
    en = HF_energy(gamma, H, V)
    F = H + 2 * get_J(gamma,V) -get_K(gamma,V)
    E, C = scipy.linalg.eigh(F,S)
    # record old energy, update density before starting loop
    C_occ = C[:, :n_occ]
    gamma=C_occ@C_occ.conj().T
    old_en = en
    iter_num = 1
    # scf loop
    while iter_num <= iters:
        en = HF_energy(gamma,H,V)
        # exit here if converged, else update fock/rediagonalize
        if np.abs(en - old_en) <= tol:
            print(f"iter #: {iter_num}")
            return en  + mol_h2o.energy_nuc()# more robust return/print statement later but total energy should suffice for now
        F = H + 2 * get_J(gamma,V) -get_K(gamma,V)
        E, C = scipy.linalg.eigh(F,S)
        C_occ = C[:, :n_occ]
        gamma=C_occ@C_occ.conj().T
        old_en = en
        iter_num += 1
    print(f"not converged")
    return en + mol_h2o.energy_nuc()


    
print(SCF())

import numpy as np
from sympy.physics.wigner import wigner_3j as wigner_3j_sy
from sympy.physics.wigner import wigner_6j as wigner_6j_sy
from sympy.physics.wigner import wigner_9j as wigner_9j_sy

########## Matrix Elements for YbOH ##############


'''
Each matrix element is a function of an input state vector and an output
state vector.
The matrix elements are packaged into dictionaries. Each Hund's Case in the
molecule gets a separate dictionary. Dictionaries are at the end of the file.
'''


def wigner_3j(*args):
    return float(wigner_3j_sy(*args))
def wigner_6j(*args):
    return float(wigner_6j_sy(*args))
def wigner_9j(*args):
    return float(wigner_9j_sy(*args))

def kronecker(a,b):         # Kronecker delta function
    if a==b:
        return 1
    else:
        return 0

def b2a_matrix(a,b,S=1/2):
    if not kronecker(a['K'],b['K'])*kronecker(a['J'],b['J'])*kronecker(a['F'],b['F'])*kronecker(a['M'],b['M']):
        return 0
    else:
        if 'F1' in b.keys():
            if not kronecker(a['F1'],b['F1']):
                return 0
        return (-1)**(b['N']-S+a['P'])*np.sqrt(2*b['N']+1)*wigner_3j(a['J'],S,b['N'],a['P'],-a['Sigma'],-a['K'])

def decouple_b_even(dcpl,b,S=1/2,I=1/2): #dcpl = decoupled
    if not kronecker(dcpl['M_F'],b['M'])*kronecker(dcpl['K'],b['K'])*kronecker(dcpl['N'],b['N']):
        return 0
    else:
        M_J=dcpl['M_N']+dcpl['M_S']
        if I==0:
            if not kronecker(M_J,b['M']):
                return 0
            else:
                return (-1)**(S-b['N']+M_J)*np.sqrt(2*b['J']+1)*\
                    wigner_3j(b['N'],S,b['J'],dcpl['M_N'],dcpl['M_S'],-M_J)
        else:
            return (-1)**(I-b['J']+dcpl['M_F']+S-b['N']+M_J)*np.sqrt((2*b['F']+1)*(2*b['J']+1))*\
                wigner_3j(b['J'],I,b['F'],M_J,dcpl['M_I'],-dcpl['M_F'])*wigner_3j(b['N'],S,b['J'],dcpl['M_N'],dcpl['M_S'],-M_J)

def decouple_b_I_even(dcpl,b,S=1/2,I=1/2):
    if not kronecker(dcpl['M_F'],b['M'])*kronecker(dcpl['K'],b['K'])*kronecker(dcpl['J'],b['J'])*kronecker(dcpl['N'],b['N']):
        return 0
    else:
        if I==0:
            return kronecker(dcpl['J'],b['J'])
        else:
            return (-1)**(I-dcpl['J']+b['M'])*np.sqrt(2*b['F']+1)*wigner_3j(b['J'],I,b['F'],dcpl['M_J'],dcpl['M_I'],-b['M'])

def recouple_J_even(dcpl_a,dcpl_b,S=1/2,I=1/2): #This function "recouples" M_N and M_S (ie dcpl_b) to form J, M_J (ie dcpl_a)
    # <N M_N S M_S|J M_J> x delta(nuclear projections): CS CG (-1)^(N-S+M_J)[J]^1/2 (N S J; M_N M_S -M_J),
    # B&C 5.87 / thesis A.6 (heff linear-elements.md sec. 1, 5.3). The phase takes M_J, not M_F (M_F - M_J is
    # half-integer for half-integer I), so any I works; one spin (M_I) or two (M_IM, M_iH).
    nuc = [q for q in ('M_I','M_IM','M_iH') if q in dcpl_a and q in dcpl_b]
    if not kronecker(dcpl_a['M_F'],dcpl_b['M_F'])*kronecker(dcpl_a['K'],dcpl_b['K'])*kronecker(dcpl_a['N'],dcpl_b['N']) or any(dcpl_a[q]!=dcpl_b[q] for q in nuc):
        return 0
    return (-1)**(dcpl_b['N']-S+dcpl_a['M_J'])*np.sqrt(2*dcpl_a['J']+1)*wigner_3j(dcpl_b['N'],S,dcpl_a['J'],dcpl_b['M_N'],dcpl_b['M_S'],-dcpl_a['M_J'])

def bBS_2_bBJ_matrix(bBS, bBJ, S=1/2, I = 5/2):
    # <(N,(S,I)G)F1|((N,S)J,I)F1> = (-1)^(N+S+I+F1)([J][G])^1/2 {N S J; I F1 G}, B&C 5.89-5.90 (heff
    # linear-elements.md sec. 5.2). I is the spin coupled to S in G (the metal; the ligand when I_M = 0, as in
    # q_numbers_bBS). A second spin coupled last, (F1 I_L) F, is a spectator: diagonal in F1, F, M.
    if 'F1' in bBJ.keys():
        F = bBJ['F1']
        if not kronecker(bBS['F1'],bBJ['F1'])*kronecker(bBS['M'],bBJ['M'])*kronecker(bBS['N'],bBJ['N'])*kronecker(bBS['F'],bBJ['F'])*kronecker(bBS['K'],bBJ['K']):
            return 0
    else:
        F = bBJ['F']
        if not kronecker(bBS['M'],bBJ['M'])*kronecker(bBS['N'],bBJ['N'])*kronecker(bBS['F'],bBJ['F'])*kronecker(bBS['K'],bBJ['K']):
            return 0
    N = bBJ['N']
    G = bBS['G']
    J = bBJ['J']
    return (-1)**(I+S+F+N)*np.sqrt((2*G+1)*(2*J+1))*wigner_6j(I,S,G,N,F,J)

def unpack(bra,ket):
    return

########## Vibronic bBJ ###########

def Parity_v_bBJ(l0,L0,K0,N0,J0,F0,M0,l1,L1,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(l0,-l1)*kronecker(L0,-L1)*kronecker(K0,-K1)*kronecker(N0,N1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1):
        return 0
    else:
        return (-1)**(N0-abs(K0))

########## Case bBJ ##############

def Parity_l_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,-K1)*kronecker(N0,N1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1):
        return 0
    else:
        return (-1)**(N0-abs(K0))

def Parity_L_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,-K1)*kronecker(N0,N1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1):
        return 0
    else:
        return (-1)**(N0)

def Rot_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(N0,N1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1):
        return 0
    else:
        return ((-1)**(-2*M0+2*I+2*S+2*N0))*\
            (N0*(N0+1)-K0**2)

def SR_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(J0,J1)*kronecker(N0,N1)*kronecker(F0,F1)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(-2*M0+2*I+N1+3*J0+S)*np.sqrt(S*(S+1)*(2*S+1)*N0*(N0+1)*(2*N0+1))*\
            wigner_6j(N0,S,J0,S,N1,1)

def IS_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(N0,N1)*kronecker(F0,F1)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(2*F0-2*M0)*\
            (-1)**(J1 + F0 + I)*wigner_6j(J1,I,F0,I,J0,1)*\
            (-1)**(J0 + N0 + S + 1)*np.sqrt((2*J1+1)*(2*J0+1))*wigner_6j(S,J1,N0,J0,S,1)*\
            np.sqrt(S*(S+1)*(2*S+1)*I*(I+1)*(2*I+1))

def T2IS_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # C^2.[I x S]^2 (builder multiplies by c sqrt6/3: c(I_zS_z - I.S/3), B&C 5.116; heff linear-elements.md sec. 4.5).
    # By T8 (thesis A.43; B&C 8.459) C^2.[I x S]^2 = -(5/3)^1/2 I.[C^2 x S]^1; T4 on F = (J I) (B&C 5.173 / thesis
    # A.41) with the ket J phase (-1)^(J'+I+F); [C^2 x S]^1 inside J = (N S) by T5 (B&C 5.169 / thesis A.38);
    # <N K||C^2||N' K> (B&C 5.148 / thesis A.47). Was off by (-1)^(N-N') (bra-J phase, permuted 9j) at K != 0.
    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    C2 = (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*wigner_3j(N0,2,N1,-K0,0,K0)
    J_C2S = np.sqrt(3*(2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*wigner_9j(J0,J1,1,N0,N1,2,S,S,1)*C2
    return -np.sqrt(5/3)*(-1)**(J1+I+F0)*wigner_6j(J1,I,F0,I,J0,1)*np.sqrt(I*(I+1)*(2*I+1))*J_C2S

def T2ISq2_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # -sum_{q=+-2} D^2*_{.q}.[I x S]^2: T2IS_bBJ with C^2 -> the molecule-frame q = +-2 components and the opposite
    # overall sign (kept, so N = N' elements and the fitted d are unchanged). Was off by (-1)^(N-N') (bra-J phase,
    # permuted 9j), the T2IS_bBJ slip.
    if not kronecker(F0,F1)*kronecker(M0,M1):
        return 0
    C2q2 = (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*sum([wigner_3j(N0,2,N1,-K0,q,K1) for q in [-2,2]])
    J_C2S = np.sqrt(3*(2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*wigner_9j(J0,J1,1,N0,N1,2,S,S,1)*C2q2
    return np.sqrt(5/3)*(-1)**(J1+I+F0)*wigner_6j(J1,I,F0,I,J0,1)*np.sqrt(I*(I+1)*(2*I+1))*J_C2S

def Iz_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # n.I = C^1.I: T4 on F = (J I) (B&C 5.173 / thesis A.41); C^1 inside J = (N S) by T2 (B&C 5.174 / thesis
    # A.39); <N K||C^1||N' K> (B&C 5.148 / thesis A.47). heff linear-elements.md sec. 2-3. Was -(n.I).
    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    C1 = (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*wigner_3j(N0,1,N1,-K0,0,K0)
    J_C1 = (-1)**(J1+N0+S+1)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_6j(N1,J1,S,J0,N0,1)*C1
    return (-1)**(J1+I+F0)*wigner_6j(J1,I,F0,I,J0,1)*np.sqrt(I*(I+1)*(2*I+1))*J_C1


def NSDPV_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # NSD-PV anapole operator C = (n_hat x S).I / I  (case b(beta-J), index 1 = ket = primed).
    # Returns the REAL coefficient  Im< bra | (n_hat x S) . I | ket >; the operator C itself is
    #     < bra | C | ket > = (i / I) * NSDPV_bBJ(bra, ket)
    # (the builder build_PTV_NSDPV carries the explicit  i  and the literal  /I , I=1/2 => x2).
    # C is a rank-0 pseudoscalar: dK=0, dF=0, dM=0 (kronecker guards below); dN=+-1 is enforced
    # by the molecule-frame 3j (N0,1,N1,-K0,0,K1), the parity-odd (P=(-1)^N) channel.
    #
    # Canonical K-general form, every factor B&C-cited (PDF page = book page + 32), per
    # docs/sio-derivation note sio-nsdpv-derivation.md section 3:
    #   - (-1)^{J1+I+F0} * 6j{J0 I F0; I J1 1} * sqrt(I(I+1)(2I+1))  : scalar-product F-reduction
    #         phase Eq. (5.140) (PDF p.198), realized as Eq. (8.220) (PDF p.472, = IS_bBJ).
    #   - sqrt(3 (2J0+1)(2J1+1)) * 9j{N0 S J0; N1 S J1; 1 1 1}       : compound rank-1 reduced
    #         m.e. Eq. (5.139) (PDF p.198), NO phase factor (sqrt3 = sqrt(2k+1), k=1).
    #   - (-1)^{N0-K0} sqrt((2N0+1)(2N1+1)) 3j(N0,1,N1,-K0,0,K1)     : direction-cosine reduced
    #         m.e. phase Eq. (5.148) (PDF p.199); letter-for-letter Sz_bBJ/StarkZ_bBJ/T2IS_bBJ.
    #   - sqrt(S(S+1)(2S+1))                                          : electron-spin reduced m.e.
    #   - global -sqrt(2)                                            : real factor of the cross-
    #         product compound-tensor constant -i*sqrt2 (Eqs. 5.113-5.118); the i goes to builder.
    # Antisymmetric: NSDPV_bBJ(a,b) = -NSDPV_bBJ(b,a), so (i/I)*NSDPV is imaginary-Hermitian
    # (the iW / -iW pattern of Karthein Eq. (B1)). Verified vs first-principles decoupled
    # construction to 2e-16 over the N<=2 basis (note section 4, 46 nonzero MEs).
    if not (kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1)):
        return 0
    return -np.sqrt(2) \
        * (-1)**(J1 + I + F0) * wigner_6j(J0, I, F0, I, J1, 1) \
        * np.sqrt(I*(I+1)*(2*I+1)) \
        * np.sqrt(3*(2*J0+1)*(2*J1+1)) * wigner_9j(N0, S, J0, N1, S, J1, 1, 1, 1) \
        * (-1)**(N0-K0) * np.sqrt((2*N0+1)*(2*N1+1)) * wigner_3j(N0, 1, N1, -K0, 0, K1) \
        * np.sqrt(S*(S+1)*(2*S+1))


def Sz_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1):
        return 0
    else:
        return (-1)**(-2*M0+2*I+3*J0+N1+S+N0-K0)*np.sqrt((2*N0+1)*(2*N1+1)*S*(S+1)*(2*S+1))*\
            wigner_6j(N0,S,J0,S,N1,1)*wigner_3j(N0,1,N1,-K0,0,K1)

def NzSz_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(K0,K1):
        return 0
    else:
        return K0*(-1)**(-2*M0+2*I+3*J0+N1+S+N0-K0)*np.sqrt((2*N0+1)*(2*N1+1)*S*(S+1)*(2*S+1))*\
            wigner_6j(N0,S,J0,S,N1,1)*wigner_3j(N0,1,N1,-K0,0,K1)

def ZeemanZ_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(M0,M1)*kronecker(N0,N1):
        return 0
    else:
        return (-1)**(F0-M0+F1+J0+I+J0-N0*-1+S)*np.sqrt((2*F0+1)*(2*F1+1)*(2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*\
            wigner_6j(J1,F1,I,F0,J0,1)*wigner_6j(S,J1,N0,J0,S,1)*wigner_3j(F0,1,F1,-M0,0,M1)

def ZeemanIZ_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # delta_NN' required: T1(I) acts on nuclear-spin space only, so it is rigorously
    # diagonal in N (and K, J). Without it, S=1/2 states with the same J from different N
    # (e.g. N=0,J=1/2 vs N=1,J=1/2) pick up spurious OPPOSITE-PARITY couplings ~|g_N| mu_N B
    # (~13 MHz at 1.5 T) -- a fake parity-violating Zeeman term. Found by B&C audit 2026-06-11
    # (B&C Eq. 9.70 term (v), p. 620).
    if not kronecker(K0,K1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(N0,N1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*(-1)**(F0+J0+1+I)*np.sqrt((2*F0+1)*(2*F1+1))*\
        wigner_6j(I,F1,J0,F0,I,1)*np.sqrt(I*(I+1)*(2*I+1))

def ZeemanLZ_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # Axial orbital/vibrational Zeeman K * D^(1)*_{0,0} (B&C Eq. 8.184, PDF p. 459; vanishes for K=0 Sigma states).
    # Previously omitted the K0 factor, collapsing to parity-odd <n_Z> (= StarkZ_bBJ).
    if not kronecker(K0,K1)*kronecker(M0,M1) or K0 == 0:
        return 0
    else:
        return K0*(-1)**(F0-M0)*wigner_3j(F0, 1, F1, -M0, 0, M1)*np.sqrt((2*F0+1)*(2*F1+1))*(-1)**(F1+J0+I+1)*\
            wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J1+N0+S+1)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_6j(N1,J1,S,J0,N0,1)*\
            (-1)**(N0-K0)*np.sqrt((2*N1+1)*(2*N0+1))*wigner_3j(N0,1,N1,-K0,0,K1)

def ZeemanPerpZ_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # Anisotropic spin-Zeeman, coefficient g_l mu_B: sum_{q=+-1} D^(1)*_{0,q} T^1_q(S) = S_Z - n_Z (n.S)
    # (B&C 7.221, 9.70(iv)), so g_par = g_S and g_perp = g_S + g_l. Same operator as ZeemanPerpZ_even_aBJ.
    # Recoupled: S_Z - n_Z (n.S) = (2/3) S_Z + (sqrt10/3) [C^2 x S]^1_Z, Delta N = 0, +-2.
    if not kronecker(K0,K1)*kronecker(M0,M1):
        return 0
    C2 = (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*wigner_3j(N0,2,N1,-K0,0,K1)
    J_C2S = np.sqrt(3*(2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*wigner_9j(J0,J1,1,N0,N1,2,S,S,1)*C2
    F_C2S = (-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*J_C2S
    return 2/3*ZeemanZ_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=S,I=I) + \
        np.sqrt(10)/3*(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*F_C2S

def ZeemanX_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(abs(M0-M1),1)*kronecker(N0,N1):
        return 0
    else:
        return (1/np.sqrt(2))*(-1)**(F0-M0+F1+J0+I+J0-N0*-1+S)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
            np.sqrt((2*J1+1)*(2*J0+1))*wigner_6j(S,J1,N0,J0,S,1)*np.sqrt(S*(S+1)*(2*S+1))*\
            sum([(-1)**(p/2+1/2)*wigner_3j(F0,1,F1,-M0,p,M1) for p in [-1,1]])

#def ZeemanPlus_bBJ():

#def ZeemanMinus_bBJ():

def T_reversal_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # Transforms T_reversal_dcpl into coupled bBJ: CG symmetry (-1)^(N+S-J)*(-1)^(J+I-F) introduces (-1)^N0,
    # required for [T, StarkZ] = 0 and [T, NzSz] = 0 across Delta N = +-1.
    if not kronecker(F0,F1)*kronecker(J0,J1)*kronecker(N0,N1)*kronecker(M0,-M1)*kronecker(K0,-K1):
        return 0
    else:
        return (-1)**(N0+F0-M0+K0)

def T_reversal_dcpl(K0,N0,M_N0,M_S0,M_I0,M_F0,K1,N1,M_N1,M_S1,M_I1,M_F1,S=1/2,I=1/2):
    if not kronecker(N0,N1)*kronecker(M_F0,-M_F1)*kronecker(M_N0,-M_N1)*kronecker(M_S0,-M_S1)*kronecker(M_I0,-M_I1)*kronecker(K0,-K1):
        return 0
    else:
        return (-1)**(M_N0-K0)*(-1)**(S-M_S0)*(-1)**(I-M_I0)


def StarkZ_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    else:
        return (-1)**(F0-M0+J0+I+F1+1+N0+S+J1+1+N0-K0)*np.sqrt((2*F0+1)*(2*F1+1)*(2*J0+1)*(2*J1+1)*(2*N0+1)*(2*N1+1))*\
            wigner_3j(F0,1,F1,-M0,0,M1)*wigner_6j(J1,F1,I,F0,J0,1)*wigner_6j(N1,J1,S,J0,N0,1)*wigner_3j(N0,1,N1,-K0,0,K1)

def StarkX_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # Lab-frame TRANSVERSE (x) electric-dipole element for case b(beta-J).
    # Built from StarkZ_bBJ (the p=0 axial element, verified-in-use by the 3.33 kHz
    # crossing-drive oracle) by the SAME axial->transverse transform the codebase uses
    # for the Zeeman channel (ZeemanZ_bBJ -> ZeemanX_bBJ, matrix_elements.py:169/196):
    #   - selection rule M0=M1 (Delta M=0)  ->  |M0-M1|=1 (Delta M=+-1);
    #   - the single lab Wigner factor wigner_3j(F0,1,F1,-M0,0,M1)  is replaced by the
    #     real combination (1/sqrt2)*sum_{p=-1,+1} (-1)**(p/2+1/2) wigner_3j(F0,1,F1,-M0,p,M1),
    #     i.e. d_x = (T^1_{p=-1}(d) - T^1_{p=+1}(d))/sqrt2  (the same p-combination and
    #     (-1)**(p/2+1/2) phase as ZeemanX_bBJ: +T^1_{-1} for p=-1, -T^1_{+1} for p=+1).
    # Every p-INDEPENDENT factor (overall phase (-1)**(...), the J and N reduced-matrix
    # parts, and the molecule-frame q=0 direction cosine wigner_3j(N0,1,N1,-K0,0,K1)) is
    # carried over UNCHANGED from StarkZ_bBJ -- only the lab F,M projection differs.
    # Phase convention follows the codebase's existing Zeeman transverse operator exactly;
    # gates depend only on |element|^2, Hermiticity, and parity structure (overall sign-free).
    if not kronecker(abs(M0-M1),1)*kronecker(K0,K1):
        return 0
    else:
        return (1/np.sqrt(2))*(-1)**(F0-M0+J0+I+F1+1+N0+S+J1+1+N0-K0)*np.sqrt((2*F0+1)*(2*F1+1)*(2*J0+1)*(2*J1+1)*(2*N0+1)*(2*N1+1))*\
            sum([(-1)**(p/2+1/2)*wigner_3j(F0,1,F1,-M0,p,M1) for p in [-1,1]])*\
            wigner_6j(J1,F1,I,F0,J0,1)*wigner_6j(N1,J1,S,J0,N0,1)*wigner_3j(N0,1,N1,-K0,0,K1)

def p_lD_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    # Complete p-type l-doubling operator (1/2)(N_+ S_+ e^{-2i phi} + N_- S_- e^{+2i phi}), Delta N = 0, +-1
    # (thesis Eq. 4.4; heff linear-elements.md sec. 4.4; matches p_lD_bBS and Arian 2026-10-20 ruling).
    # Previously carried kronecker(N0,N1) (dropping Delta N = +-1) and N0 instead of N1 in the 6j/reduced N factor.
    if not kronecker(M0,M1)*kronecker(F0,F1)*kronecker(J0,J1)*(not kronecker(K0,K1)):
        return 0
    else:
        return -np.sqrt(5/3)*(-1)**(N1+S+J0)*wigner_6j(N1,S,J0,S,N0,1)*np.sqrt(S*(S+1)*(2*S+1))*\
            np.sqrt(3)*(-1)**(1+N0+N1)*wigner_6j(2,1,1,N1,N0,N1)*np.sqrt(N1*(N1+1)*(2*N1+1))*\
            (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*\
            sum([wigner_3j(N0,2,N1,-K0,2*q,K1)*kronecker(K0,K1+2*q) for q in [-1,1]])


def q_lD_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(M0,M1)*kronecker(F0,F1)*kronecker(J0,J1)*kronecker(N0,N1)*(not kronecker(K0,K1)):
        return 0
    else:
        return sum([(-1)**(-2*M0+2*I+2*J0)*np.sqrt((2*J1+1))*(-1)**(S+J1+N0)*wigner_6j(N1,J1,S,J0,N0,0)*\
            np.sqrt(5)*(-1)**(N0+N1)*wigner_6j(2,2,0,N1,N0,N0)*(-1)**(N0-K0)*wigner_3j(N0,2,N1,-K0,2*q,K1)*\
            1/(2*np.sqrt(6))*np.sqrt((2*N0-1)*(2*N0)*(2*N0+1)*(2*N0+2)*(2*N0+3))*np.sqrt((2*N0+1)*(2*N1+1))*kronecker(K0,K1+2*q) for q in [-1,1]]) #there is ambiguity over the inclusion of extra sqrt(2J0+1)

def lD_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2): #effective term
    if not kronecker(N0,N1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(F0,F1)*(not kronecker(K0,K1)):
        return 0
    else:
        delta_L = K0-K1
        return N0*(N0+1)*(kronecker(delta_L,-2)*(-1)**(-abs(K0)) + kronecker(delta_L,2)*(-1)**(abs(K0)))

def T00_alphaZZ_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,0,F1,-M0,0,M1)*\
            (-1)**(F1+J0+I)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,0)*\
            1/(np.sqrt(3))*(-1)**(J1+N0+0+S)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_6j(N1,J1,S,J0,N0,0)*\
            (-1)**(N0-K0)*wigner_3j(N0,0,N1,-K0,0,K1)*np.sqrt((2*N0+1)*(2*N1+1))
            #To be multiplied by alpha00 = 2R(omega)d^2

def T00_alphaXXYY_bBJ(K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,0,F1,-M0,0,M1)*\
            (-1)**(F1+J0+I)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,0)*\
            -1/(np.sqrt(3))*np.sqrt((2*N0+1)*(2*N1+1))*(-1)**(N0+N1-2*S+K0+K1)*np.sqrt((2*J0+1)*(2*J1+1))*\
            sum([(-1)**(-Sigma+2*Sigma+J0-K0)*wigner_3j(J1,S,N1,(Sigma+K1),-Sigma,-K1)*wigner_3j(J0,S,N0,(Sigma+K0),-Sigma,-K0)*\
                wigner_3j(J0,0,J1,-(Sigma+K0),0,(Sigma+K1)) for Sigma in [-1/2,1/2]])
            #to be multiplied by alpha1-1 + alpha-11 = 2*(R(omega_1/2)+R(omega_3/2)
            #Note this is assuming the renner teller is small enough to ignore

def T20p_alphaZZ_bBJ(p,K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,2,F1,-M0,p,M1)*\
            (-1)**(F1+J0+I+2)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,2)*\
            1/(np.sqrt(6))*(-1)**(J1+N0+2+S)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_6j(N1,J1,S,J0,N0,2)*\
            (-1)**(N0-K0)*wigner_3j(N0,2,N1,-K0,0,K1)*np.sqrt((2*N0+1)*(2*N1+1))
            #To be multiplied by 2alpha00 = 4R(omega)d^2

def T20p_alphaXXYY_bBJ(p,K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,2,F1,-M0,p,M1)*\
            (-1)**(F1+J0+I+2)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,2)*\
            -1/(np.sqrt(6))*np.sqrt((2*N0+1)*(2*N1+1))*(-1)**(N0+N1-2*S+K0+K1)*np.sqrt((2*J0+1)*(2*J1+1))*\
            sum([(-1)**(-Sigma+2*Sigma+J0-K0)*wigner_3j(J1,S,N1,(Sigma+K1),-Sigma,-K1)*wigner_3j(J0,S,N0,(Sigma+K0),-Sigma,-K0)*\
                wigner_3j(J0,2,J1,-(Sigma+K0),0,(Sigma+K1)) for Sigma in [-1/2,1/2]])
            #to be multiplied by alpha1-1 + alpha-11 = 2*(R(omega_1/2)+R(omega_3/2)
            #Note this is assuming the renner teller is small enough to ignore

########## Case bBS ##############

#check
def Rot_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(F10, F11)*kronecker(M0,M1)*kronecker(G0,G1)*kronecker(N0,N1):
        return 0
    else:
        return (-1)**(-2*M0+2*iH+2*G0)*N0*(N0+1)-K0**2

def SR_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(F10, F11)*kronecker(M0,M1)*kronecker(N0,N1):
        return 0
    else:
        return (-1)**(-2*M0+2*iH+3*F10+N1+G0+G1+I+S+1)*np.sqrt((2*G0+1)*(2*G1+1)*N0*(N0+1)*(2*N0+1)*S*(S+1)*(2*S+1))*\
            wigner_6j(N1,G1,F10,G0,N0,1)*wigner_6j(S,G1,I,G0,S,1)

def NzSz_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # N_z S_z = (n.N)(n.S) = K C^1.S on K-diagonal kets (thesis 4.5; heff linear-elements.md sec. 4.3), complete:
    # Delta N = 0, +-1 (the latter for K != 0). Thesis A.48 as printed carries delta_NN', a truncation.
    #   C^1 (on N) . S (inside G) on F1 = (N G): B&C 5.173 / thesis A.41 -> (-1)^(N'+G+F1) {N' G' F1; G N 1}
    #   <N K||C^1||N' K> = (-1)^(N-K)([N][N'])^1/2 (N 1 N'; -K 0 K): B&C 5.148 / thesis A.47
    #   <(S I)G||S||(S I)G'> = (-1)^(G'+S+I+1)([G][G'])^1/2 {S G' I; G S 1}[S(S+1)(2S+1)]^1/2: B&C 5.174 / thesis A.39
    # Scalar on F1, so diagonal in F1, F, M (I_H spectator, B&C 5.174).
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(F10, F11)*kronecker(M0,M1):
        return 0
    C1 = (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*wigner_3j(N0,1,N1,-K0,0,K0)
    G_S = (-1)**(G1+S+I+1)*np.sqrt((2*G0+1)*(2*G1+1)*S*(S+1)*(2*S+1))*wigner_6j(S,G1,I,G0,S,1)
    return K0*(-1)**(N1+G0+F10)*wigner_6j(N1,G1,F10,G0,N0,1)*C1*G_S

def ISM_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(F10, F11)*kronecker(M0,M1)*kronecker(N0,N1)*kronecker(G0,G1):
        return 0
    else:
        return (-1)**(-2*M0+2*iH+2*N0+2*G0+I+S+G0)*np.sqrt(S*(S+1)*(2*S+1)*I*(I+1)*(2*I+1))*\
            wigner_6j(I,S,G0,S,I,1)

#check. Yuiki had N0 and G1 swapped in exponent
def T2ISM_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # C^2.[I x S]^2 = C^2.[S x I]^2 (exchange phase +1), builder x c sqrt6/3 (heff linear-elements.md sec. 4.5).
    # T4 on F1 = (N G) (B&C 5.173 / thesis A.41), ket N phase (-1)^(N'+G+F1); <N K||C^2||N' K> (B&C 5.148 /
    # thesis A.47); [S x I]^2 inside G = (S I) by T5 (B&C 5.169 / thesis A.38). Scalar on F1.
    # Was off by (-1)^(N-N') at K != 0 (N0+N0 where N'+N belongs).
    if not kronecker(F0,F1)*kronecker(F10, F11)*kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    C2 = (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*wigner_3j(N0,2,N1,-K0,0,K0)
    G_SI2 = np.sqrt(5*(2*G0+1)*(2*G1+1)*S*(S+1)*(2*S+1)*I*(I+1)*(2*I+1))*wigner_9j(G0,G1,2,S,S,1,I,I,1)
    return (-1)**(N1+G0+F10)*wigner_6j(N1,G1,F10,G0,N0,2)*C2*G_SI2

def T2QM_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # C^2.T^2(I,I), with 3I_z^2 - I^2 = sqrt6 C^2.T^2(I,I) (B&C 5.116); builder x eQq0 sqrt6/(4I(2I-1)).
    # T4 on F1 = (N G) (B&C 5.173 / thesis A.41); <N K||C^2||N' K> (B&C 5.148 / thesis A.47); T^2(I) inside
    # G = (S I) by T3 (B&C 5.175 / thesis A.40); <I||T^2(I,I)||I> by B&C 5.142 (heff linear-elements.md L3, 4.5).
    # Was off by (-1)^(N-N') at K != 0.
    if abs(I)<1:
        return 0
    if not kronecker(F0,F1)*kronecker(F10, F11)*kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    C2 = (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*wigner_3j(N0,2,N1,-K0,0,K0)
    T2I = np.sqrt((2*I-1)*(2*I)*(2*I+1)*(2*I+2)*(2*I+3))/(2*np.sqrt(6))
    G_Q = (-1)**(G0+S+I)*np.sqrt((2*G0+1)*(2*G1+1))*wigner_6j(I,G1,S,G0,I,2)*T2I
    return (-1)**(N1+G0+F10)*wigner_6j(N1,G1,F10,G0,N0,2)*C2*G_Q

def ISH_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(F0,F1)*kronecker(N0, N1)*kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    else:
        # G-reduction phase (-1)^(G'+S+1+I): the (S I)G order used by every other *_bBS term
        # (Takahashi PRL 131 183003 Suppl. Eq. 9 pattern). Takahashi Eq. 13's (-1)^(G+I+1+S) is the (I S)G
        # form and gave a spurious (-1)^(G-G') here; verified element-wise vs a literal product-basis I_H.S.
        return (-1)**(2*F0-2*M0+iH+F0+F11 + F10+N0+1+G1 + G1+S+1+I)*\
        np.sqrt(iH*(iH+1)*(2*iH+1)*(2*F10+1)*(2*F11+1)*(2*G0+1)*(2*G1+1)*S*(S+1)*(2*S+1))*\
        wigner_6j(iH,F11,F0,F10,iH,1)*wigner_6j(G1,F11,N0,F10,G0,1)*wigner_6j(S,G1,I,G0,S,1)

def T2ISH_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # I_H.[C^2 x S]^1; builder x (-sqrt10/3) c_H gives c_H(I_zS_z - I.S/3) (T8: thesis A.43, B&C 8.459;
    # heff linear-elements.md sec. 4.6). T4 on F = (F1 I_H) (B&C 5.173 / thesis A.41); [C^2 x S]^1 inside
    # F1 = (N G) by T5 (B&C 5.169 / thesis A.38); <N K||C^2||N' K> (B&C 5.148 / thesis A.47); S inside G = (S I)
    # by T2 (B&C 5.174 / thesis A.39). Was off by (-1)^(F1-F1')/sqrt((2N+1)(2N'+1)).
    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    C2 = (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*wigner_3j(N0,2,N1,-K0,0,K0)
    G_S = (-1)**(G1+S+I+1)*np.sqrt((2*G0+1)*(2*G1+1)*S*(S+1)*(2*S+1))*wigner_6j(S,G1,I,G0,S,1)
    F1_C2S = np.sqrt(3*(2*F10+1)*(2*F11+1))*wigner_9j(F10,F11,1,N0,N1,2,G0,G1,1)*C2*G_S
    return (-1)**(F11+iH+F0)*wigner_6j(F11,iH,F0,iH,F10,1)*np.sqrt(iH*(iH+1)*(2*iH+1))*F1_C2S

def StarkZ_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(G0,G1)*kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    else:
        return (-1)**(F0-M0+F1+F10+iH+F11+2*N0+G0+2-K0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            np.sqrt((2*F0+1)*(2*F1+1)*(2*F10+1)*(2*F11+1)*(2*N0+1)*(2*N1+1))*\
            wigner_6j(F11,F1,iH,F0,F10,1)*wigner_6j(N1,F11,G0,F10,N0,1)*wigner_3j(N0,1,N1,-K0,0,K1)

def ZeemanZ_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # Lab S_Z (builder x g_S mu_B; B&C 7.232): T1 (B&C 5.172 / thesis A.35), then S down the chain as the part-1
    # operator inside F = (F1 I_H) (T2: B&C 5.174 / thesis A.39), part 2 inside F1 = (N G) (T3: B&C 5.175 /
    # thesis A.40), part 1 inside G = (S I) (T2). heff linear-elements.md sec. 3.2, 4.8. Was off by (-1)^(F1-F1').
    if not kronecker(N0,N1)*kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    G_S = (-1)**(G1+S+I+1)*np.sqrt((2*G0+1)*(2*G1+1)*S*(S+1)*(2*S+1))*wigner_6j(S,G1,I,G0,S,1)
    F1_S = (-1)**(F10+N0+G1+1)*np.sqrt((2*F10+1)*(2*F11+1))*wigner_6j(G1,F11,N0,F10,G0,1)*G_S
    F_S = (-1)**(F1+F10+iH+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(F11,F1,iH,F0,F10,1)*F1_S
    return (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M0)*F_S


def ZeemanPerpZ_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # Anisotropic spin-Zeeman, coefficient g_l mu_B; operator and recoupling as in ZeemanPerpZ_bBJ.
    # [C^2 x S]^1 inside F1 = (N G) by the 9j (B&C 5.139); G_S and F chain as in ZeemanZ_bBS.
    if not kronecker(M0,M1)*kronecker(K0,K1):
        return 0
    C2 = (-1)**(N0-K0)*np.sqrt((2*N0+1)*(2*N1+1))*wigner_3j(N0,2,N1,-K0,0,K1)
    G_S = (-1)**(G1+S+I+1)*np.sqrt((2*G0+1)*(2*G1+1)*S*(S+1)*(2*S+1))*wigner_6j(S,G1,I,G0,S,1)
    F1_C2S = np.sqrt(3*(2*F10+1)*(2*F11+1))*wigner_9j(F10,F11,1,N0,N1,2,G0,G1,1)*C2*G_S
    F_C2S = (-1)**(F1+F10+iH+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(F11,F1,iH,F0,F10,1)*F1_C2S
    return 2/3*ZeemanZ_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=S,I=I,iH=iH) + \
        np.sqrt(10)/3*(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*F_C2S

def lD_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(N0,N1)*kronecker(M0,M1)*kronecker(G0,G1)*kronecker(F10,F11)*kronecker(F0,F1)*(not kronecker(K0,K1)):
        return 0
    else:
        delta_L = K0-K1
        return N0*(N0+1)*(kronecker(delta_L,-2)*(-1)**(-abs(K0)) + kronecker(delta_L,2)*(-1)**(abs(K0)))

def p_lD_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # p-type l-doubling sum_{q=+-1} e^{-2iq phi} T^2_{2q}(N,S) = (1/2)(N+S+ e^{-2i phi} + N-S- e^{2i phi});
    # H = +p_lD * this, p_lD = Takahashi's p_G (PRL 131 183003, Suppl. Eqs. 5j/6j).
    # Takahashi Suppl. Eq. 17 times (-1)^(N-N'): as printed, Eq. 17 is the literal operator with K -> -K,
    # wrong sign on Delta N = +-1. This form equals a literal product-basis construction element-wise.
    if not kronecker(F0,F1)*kronecker(F10,F11)*kronecker(M0,M1)*(not kronecker(K0,K1)):
        return 0
    else:
        return (-1)**(N0-N1)*(-1)**(N1+F11+G0)*wigner_6j(G1,N1,F11,N0,G0,1)*\
            (-1)**(G1+S+1+I)*np.sqrt((2*G0+1)*(2*G1+1)*S*(S+1)*(2*S+1))*wigner_6j(S,G1,I,G0,S,1)*\
            np.sqrt(5)*wigner_6j(1,1,2,N0,N1,N1)*np.sqrt(N1*(N1+1)*(2*N1+1))*np.sqrt((2*N0+1)*(2*N1+1))*\
            sum([(-1)**(N0-K0)*wigner_3j(N0,2,N1,-K0,2*q,K1) for q in [-1,1]])

def Parity_l_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(N0,N1)*kronecker(M0,M1)*kronecker(G0,G1)*kronecker(F10,F11)*kronecker(F0,F1)*kronecker(K0,-K1):
        return 0
    else:
        return (-1)**(N0+abs(K0))

def Parity_L_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(N0,N1)*kronecker(M0,M1)*kronecker(G0,G1)*kronecker(F10,F11)*kronecker(F0,F1)*kronecker(K0,-K1):
        return 0
    else:
        return (-1)**(N0)

#Using combined tensor form

def MQM_bBS_old(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(F10,F11)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(-2*M0+2*iH+2*F10+N0-K0)*np.sqrt((2*G0+1)*(2*G1+1)*(3)*(2*F11+1))*\
            wigner_9j(F10,F11,0,G0,G1,1,N0,N1,1)*wigner_9j(G0,G1,1,I,I,2,S,S,1)*\
            np.sqrt((2*N0+1)*(2*N1+1)*S*(S+1)*(2*S+1))*I*(2*I-1)/(np.sqrt(6)*wigner_3j(I,2,I,-I,0,I))*\
            wigner_3j(N0,1,N1,-K0,0,K1)

def MQM_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # C^1.[S x T^2(I,I)]^1, [S x T^2]^1 inside G = (S I) (B&C 5.169), as T2ISM_bBS. The 9j rows were (G; I; S),
    # the G = (I S) recoupling: off by (-1)^(G-G'). T^2(I,I) = 0 for I < 1.
    if abs(I)<1:
        return 0
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(F10,F11)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(-2*M0+2*iH+2*F10+N1+G0+F10)*wigner_6j(N1,G1,F10,G0,N0,1)*\
            (-1)**(N0-K0)*wigner_3j(N0,1,N1,-K0,0,K1)*np.sqrt((2*N0+1)*(2*N1+1))*\
            np.sqrt((2*G0+1)*(2*G1+1)*3)*wigner_9j(G0,G1,1,S,S,1,I,I,2)*\
            np.sqrt((2*S+1)*(S+1)*S)*1/(2*np.sqrt(6))*np.sqrt((2*I-1)*(2*I)*(2*I+1)*(2*I+2)*(2*I+3))
            # *I*(2*I-1)/np.sqrt(6)/wigner_3j(I,2,I,-I,0,I)
#Using Sz(3Iz-I2) format



def EDM_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(F10,F11)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(-2*M0+2*iH+2*F10+N1+G0+F10+N0-K0+G1+S+I+1)*np.sqrt((2*N0+1)*(2*N1+1)*(2*G0+1)*(2*G1+1))*\
            wigner_6j(N1,G1,F10,G0,N0,1)*wigner_6j(S,G1,I,G0,S,1)*wigner_3j(N0,1,N1,-K0,0,K1)*np.sqrt(S*(S+1)*(2*S+1))

def NSM_bBS(K0,N0,G0,F10,F0,M0,K1,N1,G1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(F10,F11)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(-2*M0+2*iH+2*F10+N1+G0+F10+N0-K0+G0+S+I+1)*np.sqrt((2*N0+1)*(2*N1+1)*(2*G0+1)*(2*G1+1))*\
            wigner_6j(G1,N1,F10,N0,G0,1)*wigner_6j(I,G1,S,G0,I,1)*wigner_3j(N0,1,N1,-K0,0,K1)*np.sqrt(I*(I+1)*(2*I+1))


######### Vibronic aBJ ##############

def Parity_v_aBJ(l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,l1,L1,K1,Sigma1,Omega1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(l0,-l1)*kronecker(L0,-L1)*kronecker(K0,-K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(Sigma0,-Sigma1)*kronecker(Omega0,-Omega1)*kronecker(P0,-P1):
        return 0
    else:
        return (-1)**(J0-S+abs(K0))


########## 174YbOH Case aBJ ##############

def Parity_l_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,-K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(Sigma0,-Sigma1)*kronecker(P0,-P1):
        return 0
    else:
        return (-1)**(J0-S+abs(K0))

def Parity_L_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,-K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(Sigma0,-Sigma1)*kronecker(P0,-P1):
        return 0
    else:
        return (-1)**(J0-S)

def Rot_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1):
        return 0
    else:
        return kronecker(Sigma0,Sigma1)*kronecker(P0,P1)*(J0*(J0+1)+S*(S+1)-(P0)**2-(Sigma0)**2-0*2*P0*Sigma0)-\
            sum([2*(-1)**(J0-(P0)+S-Sigma0)*np.sqrt((2*J0+1)*J0*(J0+1)*(2*S+1)*S*(S+1))*\
            wigner_3j(J0,1,J1,-P0,q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,1]])

            #Note: in N^2 formulation, you get -2*Omega*Sigma. Brown uses R^2 form which results in
            #a term -Omega^2 - Sigma^2. You can show for us that Omega^2 + Sigma^2 = Lambda^2 + 2 Omega*Sigma

def SO_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(Sigma0,Sigma1)*kronecker(P0,P1):
        return 0
    else:
        return K0*Sigma0

#Note: Iz term here is really Iz (a <Lz> + (b+c)<sigma>), with Lz absorbed into definition of h1/2 or h3/2

def Iz_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    # Bare molecule-frame I_z = n.I (parity-odd); diagonal in K and Sigma.
    # For parity-even 2Pi h_{1/2} = a - (b_F + 2c/3)/2, use IzLz_even_aBJ (Lambda * I_z, B&C Eq. 9.50).
    if not kronecker(K0,K1)*kronecker(Sigma0,Sigma1)*kronecker(F0,F1)*kronecker(M0,M1):
        return 0
    else:
        val=(-1)**(2*F0-2*M0+J1+I+F0+J0-P0)*wigner_6j(J1,I,F0,I,J0,1)*\
            wigner_3j(J0,1,J1,-P0,0,P1)*np.sqrt((2*J0+1)*(2*J1+1)*(2*I+1)*(I+1)*I)
        return val


def IzLz_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
#Note: You can write Iz as a spherical tensor dot product of wigner D and I. Their ordering shouldn't matter if I am consistent.

    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(K0,K1)*kronecker(Sigma0,Sigma1):
        return 0
    else:
        val=K0*(-1)**(2*F0-2*M0+J1+I+F0+J0-P0)*wigner_6j(J1,I,F0,I,J0,1)*\
            wigner_3j(J0,1,J1,-P0,0,P1)*np.sqrt((2*J0+1)*(2*J1+1)*(2*I+1)*(I+1)*I)
        # val2=K0*(-1)**(2*F0-2*M0+J0+I+F0+J0-P0)*wigner_6j(I,J1,F0,J0,I,1)*\
        #     wigner_3j(J0,1,J1,-P0,0,P1)*np.sqrt((2*J0+1)*(2*J1+1)*(2*I+1)*(I+1)*I)
        return val

def IS_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(2*F0-2*M0+J1+I+F0+S-Sigma0+J0-P0)*wigner_6j(J1,I,F0,I,J0,1)*\
            np.sqrt((2*S+1)*(S+1)*S*(2*J0+1)*(2*J1+1)*I*(I+1)*(2*I+1))*\
            sum([wigner_3j(J0,1,J1,-P0,q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,0,1]])

def IzSz_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(Sigma0,Sigma1):
        return 0
    else:
        return Sigma0*(-1)**(2*F0-2*M0+J1+I+F0+J0-P0)*wigner_6j(J1,I,F0,I,J0,1)*\
            np.sqrt((2*J0+1)*(2*J1+1)*I*(I+1)*(2*I+1))*wigner_3j(J0,1,J1,-P0,0,P1)

def T2IS2_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(F0,F1)*kronecker(M0,M1):
        return 0
    else:
        # print(K0,Sigma0,P0,J0,F0)
        val=(-1)*(-1)**(2*F0-2*M0+J1+I+F0+J0-P0+S-Sigma0)*wigner_6j(J1,I,F0,I,J0,1)*\
            np.sqrt(5*(2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1)*I*(I+1)*(2*I+1))*\
            sum([sum([(-1)**(q2)*wigner_3j(1,1,2,q1,q2-q1,-q2)*wigner_3j(S,1,S,-Sigma0,-q1,Sigma1)*\
            wigner_3j(J0,1,J1,-P0,(q2-q1),P1) for q1 in [-1,0,1]]) for q2 in [-2,2]])
        # print(val)
        return val

def ZeemanLZ_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(Sigma0,Sigma1)*kronecker(M0,M1)*kronecker(P0,P1):
        return 0
    else:
        return K0*(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
            (-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,0,P1)

def ZeemanSZ_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
            (-1)**(J0-P0+S-Sigma0)*np.sqrt((2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*\
            sum([wigner_3j(J0,1,J1,-P0,q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,0,1]])

# Anisotropic spin-Zeeman correction (Brown & Carrington eq. 7.221, parameter g_l):
#   H_l = g_l mu_B B_Z * sum_{q=+-1} D^(1)*_{0,q}(omega) T^1_q(S)
# Same matrix element form as ZeemanSZ but with q=0 dropped — operator reduces to
# (Sx Bx + Sy By) in the molecule frame. Coupling rules: DK=0, DSigma=+-1, DOmega=+-1.
# Coefficient adds to isotropic g_S as: g_perp = g_S + g_l, g_parallel = g_S.
# IMPORTANT: in a 2Pi state, this couples Pi_{1/2}<->Pi_{3/2} only. Diagonalizing
# with P_values=[1/2] alone makes the entire matrix vanish — both spin-orbit components
# must be in the basis (e.g. P_values=[1/2, 3/2]) for g_l to have any effect.
def ZeemanPerpZ_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(M0,M1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
            (-1)**(J0-P0+S-Sigma0)*np.sqrt((2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*\
            sum([wigner_3j(J0,1,J1,-P0,q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,1]])

def ZeemanParityZ_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    # Parity-dependent g_l' Zeeman (B&C Eq. 7.232 / 9.70(vi) / 9.71, PDF pp. 383, 652-653).
    # Leading (-1) comes from <Lambda=+-1|exp(+-2i phi)|Lambda=-+1> = -1 (B&C Eq. 9.67, PDF p. 651).
    if kronecker(K0,K1) or not kronecker(M0,M1):
        return 0
    else:
        return (-1)*(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
            np.sqrt((2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*\
            sum([kronecker(K1,K0-2*q)*(-1)**(J0-P0+S-Sigma0)*wigner_3j(J0,1,J1,-P0,q,P1)*wigner_3j(S,1,S,-Sigma0,-q,Sigma1) for q in [-1,1]])

def StarkZ_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(K0,K1)*kronecker(Sigma0,Sigma1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
            (-1)**(J0-P0)*wigner_3j(J0,1,J1,-P0,0,P1)*np.sqrt((2*J0+1)*(2*J1+1))


def LambdaDoubling_p2q_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1):
        return 0
    else:
        return sum([kronecker(K1,K0+2*q)*(-1)**(J0-P0+S-Sigma0)*np.sqrt((2*J0+1)*(J0+1)*J0*(2*S+1)*(S+1)*S)*\
            wigner_3j(J0,1,J1,-P0,-q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,1]])

def LambdaDoubling_q_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    # sum_{q=+-1} exp(-2iq phi) T^2_{2q}(J,J) in case (a) (B&C Eq. 9.65-9.67, PDF pp. 650-651).
    # H_even_A multiplies by -q, so -q * this = +q * B&C Eq. (9.66) (giving +-(-1)^(J-1/2)(q/2)(J+1/2)sqrt((J+1/2)^2-1)
    # on <2Pi_3/2;+-|H_LD|2Pi_1/2;+->, B&C p. 619 / PDF p. 651).
    # Was identically zero: 3j had +2*q (violating -P0 + 2q + P1 = 4q != 0) and (-1)**(2*J0-2*P0) = +1.
    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(Sigma0,Sigma1)*(not kronecker(K0,K1)):
        return 0
    else:
        return -(-1)**(J0-P0)*np.sqrt((2*J0-1)*2*J0*(2*J0+1)*(2*J0+2)*(2*J0+3)/(6*4))*\
            sum([kronecker(K1,K0+2*q)*wigner_3j(J0,2,J1,-P0,-2*q,P1) for q in [-1,1]])

def TDM_p_even_aBJ(p,q,K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(Sigma0,Sigma1):
        return 0
    else:
        TDM_p =(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,p,M1)*(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
             sum([(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,_q,P1) for _q in q])
        return TDM_p

def TDM_p_uA010_aBJ(p,K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(Sigma0,-Sigma1)*kronecker(K0,K1):
        return 0
    else:
        TDM_p =(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,p,M1)*(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
             sum([(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,_q,P1) for _q in [1,-1]])
        if P0<0:
            TDM_p*=-1
        return TDM_p

def TDM_p_kA010_aBJ(p,K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(Sigma0,-Sigma1)*kronecker(K0,-K1):
        return 0
    else:
        TDM_p =(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,p,M1)*(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
             sum([(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,_q,P1) for _q in [1,-1]])
        if P0<0:
            TDM_p*=-1
        return TDM_p

def TDM_p_B010_aBJ(p,K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(Sigma0,Sigma1)*kronecker(K0,K1):
        return 0
    else:
        TDM_p =(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,p,M1)*(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
             sum([(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,_q,P1) for _q in [0]])
        if P0<0:
            TDM_p*=-1
        return TDM_p

def TDM_p_vibronic_aBJ(p,l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,l1,L1,K1,Sigma1,Omega1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(Sigma0,Sigma1)*kronecker(l0,l1):
        return 0
    else:
        delta_L = L0-L1
        TDM_p = (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,p,M1)*(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
            sum([np.sqrt((2*J0+1)*(2*J1+1))*(-1)**(J0-P0)*wigner_3j(J0,1,J1,-P0,_q,P1)*kronecker(delta_L,_q) for _q in [-1,0,1]])
        return TDM_p

def TransitionDipole_aBJ_vibronic_noM(l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,l1,L1,K1,Sigma1,Omega1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(Sigma0,Sigma1)*kronecker(l0,l1):
        return 0
    elif not (kronecker(F0,F1) or kronecker(F0+1,F1) or kronecker(F0-1,F1)):
        return 0
    else:
        delta_L = L0-L1
        TDM_total = 1/np.sqrt((2*F1+1))*(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
            np.sqrt((2*J0+1)*(2*J1+1))*sum([(-1)**(J0-P0)*wigner_3j(J0,1,J1,-P0,_q,P1)*kronecker(delta_L,_q) for _q in [-1,0,1]])
        return TDM_total

def TransitionDipole_even_aBJ_vibronic(l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,l1,L1,K1,Sigma1,Omega1,P1,J1,F1,M1,S=1/2,I=1/2):
    return sum([(-1)**p*TDM_p_vibronic_aBJ(p,l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,l1,L1,K1,Sigma1,Omega1,P1,J1,F1,M1,S=S,I=I) for p in [-1,0,1]])

# def TDM_p_even_forbidden_aBJ(p,q,K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
#     if kronecker(Sigma0,Sigma1) and 0 in q:
#         TDM_p = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,p,M1)*(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
#             (-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,_q,P1) for _q in [0]])
#     elif (not kronecker(Sigma0,Sigma1)) and (1 in q or -1 in q):
#         TDM_p = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,p,M1)*(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(J1,F1,I,F0,J0,1)*\
#             (-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,_q,P1) for _q in [1,-1]])
#     else:
#         TDM_p = 0
#     return TDM_p

def TransitionDipole_even_aBJ(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(Sigma0,Sigma1):
        return 0
    else:
        TDM_total = sum([(-1)**(p)*TDM_p_even_aBJ(p,[-1,0,1],K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=S,I=I) for p in range(-1,2)])
             # Since L is changing, can only get q=+-1 transitions
        # TDM_plus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_zero = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_minus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,-1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_total = TDM_plus + TDM_zero + TDM_minus
        return TDM_total

def TransitionDipole_even_aBJ_forbidden(scale, K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    TDM_total = sum([(-1)**(p)*TDM_p_even_aBJ_forbidden(p,[-1,1],K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=S,I=I) for p in [-1,0,1]]) \
        + scale*sum([(-1)**(p)*TDM_p_even_aBJ_forbidden(p,[0],K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=S,I=I) for p in [-1,0,1]])
             # Since L is changing, can only get q=+-1 transitions
        # TDM_plus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_zero = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_minus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,-1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_total = TDM_plus + TDM_zero + TDM_minus
    return TDM_total

def HRTSO_A000_B010(l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,l1,L1,K1,Sigma1,Omega1,P1,J1,F1,M1):
    if not kronecker(P0,P1)*kronecker(l0,L1)*kronecker(l1,L0)*kronecker(Sigma0,Sigma1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(F0,F1)*kronecker(K0,K1):
        return 0
    else:
        if P0>0:
            return 1
        elif P0<0:
            return -1


def HRTSO_A000_uA010(l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,l1,L1,K1,Sigma1,Omega1,P1,J1,F1,M1):
    if not kronecker(P0,P1)*kronecker(Sigma0,-Sigma1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(F0,F1)*kronecker(L0,-L1):
        return 0
    else:
        if P0>0:
            return 1
        elif P0<0:
            return -1

def HRTSO_A000_kA010(l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,l1,L1,K1,Sigma1,Omega1,P1,J1,F1,M1):
    if not kronecker(P0,P1)*kronecker(Sigma0,-Sigma1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(F0,F1)*kronecker(L0,L1):
        return 0
    else:
        if P0>0:
            return 1
        elif P0<0:
            return -1

def convert_X010_vibronic(l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1):
    if not kronecker(P0,P1)*kronecker(Sigma0,Sigma1)*kronecker(K0,K1)*kronecker(J0,J1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(l0,K1):
        return 0
    else:
        return 1

def convert_A000_vibronic(l0,L0,K0,Sigma0,Omega0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1):
    if not kronecker(P0,P1)*kronecker(Sigma0,Sigma1)*kronecker(K0,K1)*kronecker(J0,J1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(L0,K1):
        return 0
    else:
        return 1


def TransitionDipole_even_aBJ_noM(K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not kronecker(Sigma0,Sigma1):
        return 0
    elif not (kronecker(F0,F1) or kronecker(F0+1,F1) or kronecker(F0-1,F1)):
        return 0
    else:
        TDM_total = 1/np.sqrt((2*F1+1))*sum([
            (-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
                wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1)\
                for q in range(-1,2)]) # If L is changing, can only get q=+-1 transitions
        # TDM_plus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_zero = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_minus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,-1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_total = TDM_plus + TDM_zero + TDM_minus
        return TDM_total

def TransitionDipole_even_aBJ_noM_forbidden(scale, K0,Sigma0,P0,J0,F0,M0,K1,Sigma1,P1,J1,F1,M1,S=1/2,I=1/2):
    if not (kronecker(F0,F1) or kronecker(F0+1,F1) or kronecker(F0-1,F1)):
        return 0
    else:
        TDM_total = (not kronecker(Sigma0,Sigma1))*1/np.sqrt((2*F1+1))*sum([(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
            wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1)\
            for q in [-1,1]]) \
            + scale*kronecker(Sigma0,Sigma1)*1/np.sqrt((2*F1+1))*sum([(-1)**(F1+J0+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
            wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1)\
            for q in [0]]) # If L is changing, can only get q=+-1 transitions
        # TDM_plus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_zero = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_minus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,-1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_total = TDM_plus + TDM_zero + TDM_minus
        return TDM_total

########## 173YbOH Case aBJ ##############

def Parity_odd_l_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,-K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(Sigma0,-Sigma1)*kronecker(P0,-P1)*kronecker(F10,F11):
        return 0
    else:
        return (-1)**(J0-S+abs(K0))

def Parity_odd_L_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,-K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(Sigma0,-Sigma1)*kronecker(P0,-P1)*kronecker(F10,F11):
        return 0
    else:
        return (-1)**(J0-S)

def SO_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(J0,J1)*kronecker(Sigma0,Sigma1)*kronecker(P0,P1)*kronecker(F10,F11):
        return 0
    else:
        return K0*Sigma0

def Rot_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # B&C Eq. (9.38) (PDF p. 633): diagonal R^2 plus off-diagonal spin-uncoupling -2 T^1_q(J) T^1_q(S) (q=+-1).
    # Matches Rot_even_aBJ: Sigma/P deltas apply only to the diagonal term, not the guard.
    if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(F10,F11)*kronecker(M0,M1)*kronecker(J0,J1):
        return 0
    else:
        return kronecker(Sigma0,Sigma1)*kronecker(P0,P1)*(J0*(J0+1)+S*(S+1)-P0**2-Sigma0**2)-\
            2*(-1)**(J0-(P0)+S-Sigma0)*np.sqrt((2*J0+1)*J0*(J0+1)*(2*S+1)*S*(S+1))*\
            sum([wigner_3j(J0,1,J1,-P0,q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,1]])

def ILM_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,
                K1,Sigma1,P1,J1,F11,F1,M1,
                S=1/2, I=5/2, iH=1/2):
    if not (kronecker(K0,K1)*kronecker(Sigma0,Sigma1)*kronecker(P0,P1)*
            kronecker(F10,F11)*kronecker(F0,F1)*kronecker(M0,M1)):
        return 0
    phase = (-1)**(J1 + I + F10 + J0 - P0)
    return (K0 * phase
            * wigner_6j(J1, I, F10, I, J0, 1)
            * wigner_3j(J0, 1, J1, -P0, 0, P1)
            * np.sqrt((2*J0+1)*(2*J1+1)*(2*I+1)*I*(I+1)))

# def ILM_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
#     if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1)*kronecker(F10,F11)*kronecker(Sigma0,Sigma1)*kronecker(P0,P1):
#         return 0
#     else:
#         return K0*(-1)**(J1+I+F10)*wigner_6j(J1,I,F10,I,J0,1)*\
#             (-1)**(J0-P0)*wigner_3j(J0,1,J1,-P0,0,P1)*\
#             np.sqrt((2*J0+1)*(2*J1+1)*(2*I+1)*(I+1)*I)

def T2q2_ISM_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,
                     K1,Sigma1,P1,J1,F11,F1,M1,
                     S=1/2, I=5/2, iH=1/2):
    if I == 0:  # sqrt(I(I+1)(2I+1)) = 0, while the phase below is a half-integer power (NaN)
        return 0
    if not (kronecker(F0,F1)*kronecker(F10,F11)*kronecker(M0,M1)):
        return 0
    phase = -1 * (-1)**(2*F0 - 2*M0 + J1 + I + F10 + J0 - P0 + S - Sigma0)
    pref  = (phase
             * wigner_6j(J1, I, F10, I, J0, 1)
             * np.sqrt(5*(2*J0+1)*(2*J1+1)
                       * S*(S+1)*(2*S+1)
                       * I*(I+1)*(2*I+1)))
    return pref * sum([
        sum([
            kronecker(K0, -K1) *
            wigner_3j(1, 1, 2, q1, q2 - q1, -q2) *
            wigner_3j(S, 1, S, -Sigma0, -q1, Sigma1) *
            wigner_3j(J0, 1, J1, -P0, (q2 - q1), P1)
            for q1 in (-1, 0, 1)
        ])
        for q2 in (-2, 2)
    ])

#Check derivation
# def T2q2_ISM_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
#     if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(F10,F11):
#         return 0
#     else:
#         return (-1)*(-1)**(J1+I+F10+J0-P0+S-Sigma0)*\
#             wigner_6j(J1,I,F10,I,J0,1)*np.sqrt((2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1)*I*(I+1)*(2*I+1))*\
#             sum([(-1)**(q)*kronecker(K0,-K1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1)*wigner_3j(J0,1,J1,-P0,-q,P1) for q in [-1,1]])

#Check derivation
def T2q0_IM_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if abs(I)<1:
        return 0
    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(F10,F11)*kronecker(K0,K1)*kronecker(P0,P1)*kronecker(K0,K1)*kronecker(Sigma0,Sigma1):
        return 0
    else:
        return 1/4*(-1)**(J1+I+F10+J0-P0)*wigner_6j(J1,I,F10,I,J0,2)*\
            wigner_3j(J0,2,J1,-P0,0,P1)*np.sqrt((2*J0+1)*(2*J1+1))/\
            wigner_3j(I,2,I,-I,0,I)

# Second-nucleus (iH) factor of X^1(J-space).T^1(I_H) in |(J I)F1, iH; F M>, coupled F1 = J + I (I = metal spin), then
# F = F1 + iH (q_numbers_odd_aBJ). B&C Eq. 5.173 (F1 + iH -> F), Eq. 5.174 (J + I -> F1), Eq. 5.179 (<iH||I||iH>):
#   (-1)^(F1'+F+iH) {iH F1' F; F1 iH 1} (-1)^(F1'+J+1+I) [(2F1+1)(2F1'+1)]^1/2 {J' F1' I; F1 J 1} [iH(iH+1)(2iH+1)]^1/2
# times <J||X^1||J'>, the J-space factor of the metal elements ILM_odd_aBJ / T2q2_ISM_odd_aBJ. Connects ΔF1 = 0, ±1.
# At I = 0 it reduces to the even-path IzLz_even_aBJ / T2IS2_even_aBJ on iH. Checked element by element against a
# Clebsch-Gordan product-basis construction (Laser-Cooling-Sims phase-audit-takahashi/p2-h-element-notes.md).
def IH_recouple_odd_aBJ(J0,F10,F0,J1,F11,I,iH):
    return ((-1)**(F11 + F0 + iH) * wigner_6j(iH, F11, F0, F10, iH, 1)
            * (-1)**(F11 + J0 + 1 + I) * np.sqrt((2*F10+1)*(2*F11+1)) * wigner_6j(J1, F11, I, F10, J0, 1)
            * np.sqrt(iH*(iH+1)*(2*iH+1)))

def IHL_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,
                K1,Sigma1,P1,J1,F11,F1,M1,
                S=1/2, I=5/2, iH=1/2):
    if not (kronecker(K0,K1)*kronecker(Sigma0,Sigma1)*kronecker(P0,P1)*
            kronecker(F0,F1)*kronecker(M0,M1)):
        return 0
    return (K0 * (-1)**(J0 - P0)
            * wigner_3j(J0, 1, J1, -P0, 0, P1)
            * np.sqrt((2*J0+1)*(2*J1+1))
            * IH_recouple_odd_aBJ(J0, F10, F0, J1, F11, I, iH))

# T^2(I_H,S)_{q=±2}  (Frosch–Foley d term)
def T2q2_IHS_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,
                     K1,Sigma1,P1,J1,F11,F1,M1,
                     S=1/2, I=5/2, iH=1/2):
    if iH == 0:  # no second nuclear spin: the element vanishes
        return 0
    if not (kronecker(F0,F1)*kronecker(M0,M1)):
        return 0
    phase = -1 * (-1)**(J0 - P0 + S - Sigma0)
    pref  = (phase
             * IH_recouple_odd_aBJ(J0, F10, F0, J1, F11, I, iH)
             * np.sqrt(5*(2*J0+1)*(2*J1+1)
                       * S*(S+1)*(2*S+1)))
    return pref * sum([
        sum([
            kronecker(K0, -K1) *
            wigner_3j(1, 1, 2, q1, q2 - q1, -q2) *
            wigner_3j(S, 1, S, -Sigma0, -q1, Sigma1) *
            wigner_3j(J0, 1, J1, -P0, (q2 - q1), P1)
            for q1 in (-1, 0, 1)
        ])
        for q2 in (-2, 2)
    ])


# Check derivation
# def iHS_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
#     if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1):
#         return 0
#     else:
#         return (-1)**(2*F0-2*M0+F11+iH+F0+J1+I+F10+S-Sigma0+J0-P0)*wigner_6j(J1,I,F0,I,J0,1)*\
#             wigner_6j(J1,I,F0,I,J0,1)*np.sqrt((2*S+1)*(S+1)*S*(2*J0+1)*(2*J1+1)*I*(I+1)*(2*I+1))*\
#             sum([wigner_3j(J0,1,J1,-P0,q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,0,1]])

# def T2iHS_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
#     if not kronecker(K0,K1)*kronecker(F0,F1)*kronecker(M0,M1):
#         return 0
#     else:
#         return (-1)**(2*F0-2*M0+J1+I+F0+J0-P0+S-Sigma0)*wigner_6j(J1,I,F0,I,J0,1)*\
#             np.sqrt(5*(2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1)*I*(I+1)*(2*I+1))*\
#             sum([(-1)**(q)*wigner_3j(1,1,2,q,-q,0)*wigner_3j(S,1,S,-Sigma0,-q,Sigma1)*\
#             wigner_3j(J0,1,J1,-P0,-q,P1) for q in [-1,0,1]])

#Check derivation
def LambdaDoubling_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(F0,F1)*kronecker(M0,M1)*kronecker(F10,F11)*kronecker(J0,J1)*(not kronecker(K0,K1)):
        return 0
    else:
        return (-1)**(J0-P0+S-Sigma0)*np.sqrt((2*J0+1)*(J0+1)*J0*(2*S+1)*(S+1)*S)*\
            sum([kronecker(K0,K1-2*q)*wigner_3j(J0,1,J1,-P0,-q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,1]])


def ZeemanLZ_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1)*kronecker(Sigma0,Sigma1):
        return 0
    else:
        return K0*(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+F10+iH+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(F11,F1,iH,F0,F10,1)*\
            (-1)**(F11+J0+I+1)*np.sqrt((2*F10+1)*(2*F11+1))*wigner_6j(J1,F11,I,F10,J0,1)*\
            (-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,0,P1)

def ZeemanSZ_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+F10+iH+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(F11,F1,iH,F0,F10,1)*\
            (-1)**(F11+J0+I+1)*np.sqrt((2*F10+1)*(2*F11+1))*wigner_6j(J1,F11,I,F10,J0,1)*\
            (-1)**(J0-P0+S-Sigma0)*np.sqrt((2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*\
            sum([wigner_3j(J0,1,J1,-P0,q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,0,1]])

# Anisotropic spin-Zeeman correction (B&C eq. 7.221, parameter g_l), odd-isotopologue version.
def ZeemanPerpZ_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+F10+iH+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(F11,F1,iH,F0,F10,1)*\
            (-1)**(F11+J0+I+1)*np.sqrt((2*F10+1)*(2*F11+1))*wigner_6j(J1,F11,I,F10,J0,1)*\
            (-1)**(J0-P0+S-Sigma0)*np.sqrt((2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*\
            sum([wigner_3j(J0,1,J1,-P0,q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,1]])

def ZeemanParityZ_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # Parity-dependent g_l' Zeeman (B&C Eq. 7.232 / 9.70(vi) / 9.71, PDF pp. 383, 652-653).
    # Leading (-1) comes from <Lambda=+-1|exp(+-2i phi)|Lambda=-+1> = -1 (B&C Eq. 9.67, PDF p. 651),
    # matching ZeemanParityZ_even_aBJ under I = 0 spectator reduction.
    if kronecker(K0,K1) or not kronecker(M0,M1):
        return 0
    else:
        return (-1)*(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+F10+iH+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(F11,F1,iH,F0,F10,1)*\
            (-1)**(F11+J0+I+1)*np.sqrt((2*F10+1)*(2*F11+1))*wigner_6j(J1,F11,I,F10,J0,1)*\
            np.sqrt((2*J0+1)*(2*J1+1)*S*(S+1)*(2*S+1))*\
            sum([kronecker(K0,K1-2*q)*(-1)**(J0-P0+S-Sigma0)*wigner_3j(J0,1,J1,-P0,-q,P1)*wigner_3j(S,1,S,-Sigma0,q,Sigma1) for q in [-1,1]])

def StarkZ_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(K0,K1)*kronecker(Sigma0,Sigma1):
        return 0
    else:
        return (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*\
            (-1)**(F1+F10+iH+1)*np.sqrt((2*F0+1)*(2*F1+1))*wigner_6j(F11,F1,iH,F0,F10,1)*\
            (-1)**(F11+J0+I+1)*np.sqrt((2*F10+1)*(2*F11+1))*wigner_6j(J1,F11,I,F10,J0,1)*\
            (-1)**(J0-P0)*wigner_3j(J0,1,J1,-P0,0,P1)*np.sqrt((2*J0+1)*(2*J1+1))

def TDM_p_odd_aBJ(p,K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2,q=(-1,0,1)):
    if not kronecker(Sigma0,Sigma1):
        return 0
    else:
        TDM_p = sum([
            (-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,p,M1)*(-1)**(F1+F10+iH+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
                wigner_6j(F11,F1,iH,F0,F10,1)*(-1)**(F11+J0+I+1)*np.sqrt((2*F10+1)*(2*F11+1))*\
                wigner_6j(J1,F11,I,F10,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,_q,P1)
                for _q in q]) # If L is changing, can only get q=+-1 transitions
        return TDM_p

def TDM_p_odd_aBJ_q(p,q,K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    # build_p_TDM_aBJ adapter matching TDM_p_even_aBJ(p, q, ...) signature while keeping TDM_p_odd_aBJ positional-compatible.
    return TDM_p_odd_aBJ(p,K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=S,I=I,iH=iH,q=q)

def TransitionDipole_odd_aBJ(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(Sigma0,Sigma1):
        return 0
    else:
        TDM_total = sum([(-1)**(p)*\
            TDM_p_odd_aBJ(p,K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=S,I=I,iH=iH)\
            for p in range(-1,2)])
        # TDM_plus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_zero = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_minus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,-1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_total = TDM_plus + TDM_zero + TDM_minus
        return TDM_total

def TransitionDipole_odd_aBJ_noM(K0,Sigma0,P0,J0,F10,F0,M0,K1,Sigma1,P1,J1,F11,F1,M1,S=1/2,I=5/2,iH=1/2):
    if not kronecker(Sigma0,Sigma1)*(not kronecker(K0,K1)):
        return 0
    elif not (kronecker(F0,F1) or kronecker(F0+1,F1) or kronecker(F0-1,F1)):
        return 0
    else:
        TDM_total = 1/np.sqrt(2*F1+1)*sum([(-1)**(F1+F10+iH+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
                        wigner_6j(F11,F1,iH,F0,F10,1)*(-1)**(F11+J0+I+1)*np.sqrt((2*F10+1)*(2*F11+1))*\
                        wigner_6j(J1,F11,I,F10,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1)\
                        for q in range(-1,2)]) # Since L is changing, can only get q=+-1 transitions
        # TDM_plus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_zero = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,0,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_minus = sum([(-1)**(F0-M0)*wigner_3j(F0,1,F1,-M0,-1,M1)*(-1)**(F1+J+I+1)*np.sqrt((2*F0+1)*(2*F1+1))*\
        #     wigner_6j(J1,F1,I,F0,J0,1)*(-1)**(J0-P0)*np.sqrt((2*J0+1)*(2*J1+1))*wigner_3j(J0,1,J1,-P0,q,P1) for q in range(-1,2)])
        # TDM_total = TDM_plus + TDM_zero + TDM_minus
        return TDM_total

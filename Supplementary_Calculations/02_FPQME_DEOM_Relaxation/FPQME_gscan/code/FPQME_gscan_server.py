#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dense g scan for Fig. 1(c), fixed zeta=1 and epsilon=0 (63 full FP-QME trajectories).

The full uploaded server generator is unchanged. Propagation uses its exact
real Hermitian-basis representation for speed; no Lindblad terms, projections,
state normalization, or eigenmode truncation are introduced. Passing sampled
spin diagnostics is not a certificate that a nonpositive joint state is physical.
"""
import os
import sys
import time
import json
import csv
import argparse
import hashlib
import platform
from pathlib import Path
from datetime import datetime

# Change these numerical controls here, or use command-line arguments.
T_MAX = 1500.0
N_TIMES = 15001
CHUNK_SIZE = 50
CHECK_JOINT_EVERY = 50   # spin state is checked at EVERY output time

DEFAULT_PARAMETERS = dict(
    zeta_input=1.0, Delta=5.0, epsilon=0.0,
    g=2.5, beta=1.0, barOmega=1.000562895442171,
    bar_zeta=0.9987979339035183, delta0=0.08029553992562366,
    delta1=0.07681533814123918, delta2=-0.0006022080159356902,
    Ncut=100, include_E0=True)



# Dense scan: g=0.50,...,3.00 (step 0.05), with extra samples at
# g=1.20,...,1.50 (step 0.02). Integer arithmetic avoids duplicates.
import math
G_LIST = sorted(set(range(50,301,5)) | set(range(120,151,2)))
G_LIST = [x/100.0 for x in G_LIST]
assert len(G_LIST)==63
OMEGA_EFF = math.sqrt(DEFAULT_PARAMETERS['barOmega']**2 - DEFAULT_PARAMETERS['bar_zeta']**2/4.0)
G_CROSSOVER = 1.34   # previous estimate of wave-packet separation scale, NOT a phase transition

def build_tasks(ncut=100):
    tasks=[]
    for i,g in enumerate(G_LIST):
        p=dict(DEFAULT_PARAMETERS, g=g, Ncut=ncut, epsilon=0.0)
        assert p['zeta_input']==1.0
        key='g'+('{:.2f}'.format(g)).replace('.','p')
        tasks.append(dict(task_id=i,panel='fig1c_gscan',case=key,
                          parameter_source='original run 15932 Fig.1(c), full precision',
                          omega_eff=OMEGA_EFF,parameters=p))
    return tasks


GENERATOR_EQUATION = '-i[Hbar,rho] - bar_zeta/(beta*barOmega)[X,[X,rho]] - i*bar_zeta/2[X,{P,rho}] - sqrt(2)*g*delta0[sigma_z,[P,rho]] - sqrt(2)*g*delta1[sigma_z,[X,rho]] + i*sqrt(2)*g*delta2/2*(sigma_z*rho*X-X*rho*sigma_z)'


GENERATOR_REVISION = 'fpqme_delta2_sandwich_plus'


def validate_parameters(p):
    required = set(DEFAULT_PARAMETERS)
    if set(p)!=required:
        raise ValueError('Parameter keys mismatch: missing={}, extra={}'.format(
            sorted(required-set(p)),sorted(set(p)-required)))
    if isinstance(p['Ncut'],bool) or not isinstance(p['Ncut'],int) or p['Ncut']<2:
        raise ValueError('Ncut must be an integer >=2.')
    if not isinstance(p['include_E0'],bool):
        raise ValueError('include_E0 must be boolean.')
    for key,value in p.items():
        if key not in ('Ncut','include_E0') and not np.isfinite(value):
            raise ValueError('Nonfinite parameter: '+key)
    if p['beta']<=0 or p['barOmega']<=0 or p['bar_zeta']<0:
        raise ValueError('Require beta>0, barOmega>0, bar_zeta>=0.')
    if p['barOmega']**2-p['bar_zeta']**2/4.0<=0:
        raise ValueError('The effective frequency must be real and positive.')


def parameter_fingerprint(p):
    return hashlib.sha256(json.dumps(p,sort_keys=True).encode('utf-8')).hexdigest()


def build_liouvillian(parameters):
    """修正后的完整 FP-QME；delta2 夹心项取正号；column-major vec。"""
    ncut = parameters['Ncut']
    Delta = parameters['Delta']
    epsilon = parameters['epsilon']
    g = parameters['g']
    beta = parameters['beta']
    barOmega = parameters['barOmega']
    bar_zeta = parameters['bar_zeta']
    delta0 = parameters['delta0']
    delta1 = parameters['delta1']
    delta2 = parameters['delta2']
    d = 2 * ncut
    ib = sp.eye(ncut, format='csc', dtype=complex)
    ispin = sp.eye(2, format='csc', dtype=complex)
    a = sp.diags(np.sqrt(np.arange(1, ncut, dtype=float)), 1,
                 shape=(ncut, ncut), format='csc', dtype=complex)
    adag = a.getH()
    x = sp.kron((a + adag) / np.sqrt(2.0), ispin, format='csc')
    p = sp.kron((a - adag) / (1j * np.sqrt(2.0)), ispin, format='csc')
    number = sp.kron(adag @ a, ispin, format='csc')
    sx = sp.kron(ib, sp.csc_matrix([[0., 1.], [1., 0.]]), format='csc')
    sz = sp.kron(ib, sp.csc_matrix([[1., 0.], [0., -1.]]), format='csc')
    identity = sp.eye(d, format='csc', dtype=complex)
    sqrt2g = np.sqrt(2.0) * g
    # Hbar 中的 (1 + delta2/2) 耦合仍保留，与最后的夹心项不同。
    hnh = (0.5 * (epsilon * sz + Delta * sx) + barOmega * number
           + sqrt2g * (1.0 + delta2 / 2.0 - 1j * delta1) * (sz @ x)
           - 1j * sqrt2g * delta0 * (sz @ p)
           + 0.5 * bar_zeta * (x @ p)
           - 1j * bar_zeta / (beta * barOmega) * (x @ x)).tocsc()
    liou = (-1j * (sp.kron(identity, hnh, format='csc')
                   - sp.kron(hnh.conj(), identity, format='csc'))).tocsc()
    # 逐项加入，不同时保留多个大矩阵，也不构造 A=iL。
    # -bar_zeta/(beta*barOmega) [X,[X,rho]] 的夹心部分。
    liou += (2.0 * bar_zeta / (beta * barOmega)) * sp.kron(x.T, x, format='csc')
    # -i*bar_zeta/2 [X,{P,rho}]：外层对易子、内层反对易子。
    liou += (-1j * bar_zeta / 2.0) * (sp.kron(p.T, x, format='csc')
                                       - sp.kron(x.T, p, format='csc'))
    liou += sqrt2g * delta0 * (sp.kron(p.T, sz, format='csc')
                                + sp.kron(sz.T, p, format='csc'))
    liou += sqrt2g * delta1 * (sp.kron(x.T, sz, format='csc')
                                + sp.kron(sz.T, x, format='csc'))
    # 新增 +i*sqrt(2)*g*delta2/2 (sigma_z*rho*X - X*rho*sigma_z)。
    # vec(A*rho*B) = (B.T kron A) vec(rho)，此处必须是转置 .T。
    # 前面的 + 是方程的代数符号；delta2 自身可以为负。
    liou += (1j * sqrt2g * delta2 / 2.0) * (
        sp.kron(x.T, sz, format='csc')
        - sp.kron(sz.T, x, format='csc'))
    liou = liou.tocsc()
    liou.sum_duplicates()
    liou.eliminate_zeros()
    return liou, d


def hermitian_basis_transform(d):
    """稀疏酉矩阵 U：columns=vec(B_k)，B_k 是全部 d^2 个厄米基。"""
    m = d * d
    rows = list(np.arange(d) * (d + 1))
    cols = list(range(d))
    data = [1.0] * d
    k = d
    scale = 1.0 / np.sqrt(2.0)
    for j in range(1, d):
        for i in range(j):
            ij, ji = i + j * d, j + i * d
            rows.extend([ij, ji, ij, ji])
            cols.extend([k, k, k + 1, k + 1])
            data.extend([scale, scale, -1j * scale, 1j * scale])
            k += 2
    assert k == m
    return sp.csc_matrix((data, (rows, cols)), shape=(m, m))


def real_liouvillian(liou, d):
    u = hermitian_basis_transform(d)
    transformed = (u.getH() @ (liou @ u)).tocsc()
    transformed.sum_duplicates()
    transformed.eliminate_zeros()
    imag_max = float(np.max(np.abs(transformed.data.imag))) if transformed.nnz else 0.0
    scale = max(1.0, float(np.max(np.abs(transformed.data))) if transformed.nnz else 0.0)
    if imag_max > 1.e-12 * scale:
        raise ValueError('变换后矩阵并非数值实矩阵；请检查厄米性保持，不可直接丢弃虚部。')
    # 使用独立的 float64 稀疏 data，不把 complex128 的稠密数组先造出来。
    real_matrix = sp.csc_matrix((transformed.data.real.copy(),
                                 transformed.indices.copy(),
                                 transformed.indptr.copy()), shape=transformed.shape)
    real_matrix.eliminate_zeros()
    return real_matrix, imag_max, scale


def sparse_bytes(mat):
    return mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes


def initial_density(parameters, oscillator_state='vacuum', spin_state='up'):
    n = parameters['Ncut']
    if oscillator_state == 'vacuum':
        weights = np.zeros(n)
        weights[0] = 1.0
    else:
        weights = np.exp(-parameters['beta'] * parameters['barOmega'] * np.arange(n))
        weights /= weights.sum()
    spin = np.array([1., 0.], dtype=complex) if spin_state == 'up' else np.array([0., 1.], dtype=complex)
    return np.kron(np.diag(weights), np.outer(spin, spin.conj()))


def propagate_chunks(liou, rho0_vec, times, chunk_size):
    """Yield (output index, vec(rho)) at the actual requested times.

    Each block is relative to the time of its incoming state. In particular,
    later blocks begin at one time step, not at zero. Singleton blocks also
    propagate. The state passed to the next block is never normalized.
    """
    current = rho0_vec.copy()
    current_time = 0.0
    for first in range(0, len(times), chunk_size):
        last = min(first + chunk_size, len(times))
        relative = times[first:last] - current_time
        if len(relative) == 1:
            block = expm_multiply(float(relative[0]) * liou, current)[None, :]
        else:
            block = expm_multiply(liou, current, start=float(relative[0]),
                                  stop=float(relative[-1]), num=len(relative), endpoint=True)
        for j in range(len(block)):
            yield first + j, block[j]
        current = np.asarray(block[-1]).copy()
        current_time = float(times[last - 1])


def partial_trace_spin(vec, ncut):
    rho = np.asarray(vec).reshape((2*ncut, 2*ncut), order='F')
    return np.einsum('aiaj->ij', rho.reshape(ncut, 2, ncut, 2))


def inspect_state(vec, ncut, joint_check=False):
    rho_s = partial_trace_spin(vec, ncut)
    tr = np.trace(rho_s)
    sx = rho_s[0, 1]+rho_s[1, 0]
    sy = 1j*(rho_s[0, 1]-rho_s[1, 0])
    sz = rho_s[0, 0]-rho_s[1, 1]
    eig_min = float(np.linalg.eigvalsh((rho_s+rho_s.conj().T)/2)[0])
    row = dict(sigma_x=float(sx.real), sigma_y=float(sy.real), sigma_z=float(sz.real),
               bloch_length=float(np.sqrt(sx.real**2+sy.real**2+sz.real**2)),
               spin_min_eigenvalue=eig_min, spin_trace_error=float(abs(tr-1)),
               spin_hermiticity_error=float(np.linalg.norm(rho_s-rho_s.conj().T)),
               trace_real=float(tr.real), trace_imag=float(tr.imag),
               pauli_max_imaginary=float(max(abs(sx.imag),abs(sy.imag),abs(sz.imag))),
               joint_min_eigenvalue=float('nan'))
    for i in range(2):
        for j in range(2):
            row['rho{}{}_real'.format(i,j)] = float(rho_s[i,j].real)
            row['rho{}{}_imag'.format(i,j)] = float(rho_s[i,j].imag)
    if joint_check:
        rho = vec.reshape((2*ncut, 2*ncut), order='F')
        row['joint_min_eigenvalue'] = float(np.linalg.eigvalsh((rho+rho.conj().T)/2)[0])
    return row


def peak_memory_bytes():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak*(1 if sys.platform=='darwin' else 1024))
    except ImportError:
        return None




def run_dynamics(p, args):
    out = args.output_dir
    if out.exists():
        raise ValueError('Output directory already exists; use a new --output-dir.')
    out.mkdir(parents=True)
    started = time.perf_counter()
    L, d = build_liouvillian(p)
    trace_defect = float(np.linalg.norm(L.T.dot(np.eye(d).reshape(-1,order='F'))))
    # This is an invertible change of all d^2 coordinates, not a mode truncation.
    U = hermitian_basis_transform(d)
    B, imag_max, scale = real_liouvillian(L,d)
    B = B.tocsr()
    original_bytes = sparse_bytes(L)
    del L
    initial = initial_density(p,args.oscillator_state,args.spin_state).reshape(-1,order='F')
    coefficients = U.getH().dot(initial)
    if np.max(np.abs(coefficients.imag)) > 1e-12:
        raise RuntimeError('Initial Hermitian-basis coordinates must be real.')
    state0 = coefficients.real.copy()
    times = np.linspace(0.,args.tmax,args.nt)
    metadata = dict(parameters=p,generator_equation=GENERATOR_EQUATION,
                    task_id=args.task['task_id'], panel=args.task['panel'],
                    case=args.task['case'],
                    parameter_source=args.task['parameter_source'],
                    omega_eff=args.task['omega_eff'],
                    epsilon_over_omega_eff=p['epsilon']/args.task['omega_eff'],
                    g_eff=p['g']*(1.0+p['delta2']/2.0)*math.sqrt(p['barOmega']/args.task['omega_eff']),
                    generator_revision=GENERATOR_REVISION,
                    parameter_fingerprint=parameter_fingerprint(p),
                    method='full sparse FP-QME; expm_multiply in an equivalent real Hermitian basis',
                    no_model_replacement=True,no_full_spectrum_diagonalization=True,
                    no_state_renormalization=True,no_positivity_projection=True,
                    Hilbert_dimension=d,Liouvillian_dimension=d*d,
                    trace_preservation_defect=trace_defect,
                    complex_generator_storage_bytes=original_bytes,
                    real_generator_storage_bytes=sparse_bytes(B),
                    real_basis_imaginary_roundoff_max=imag_max,
                    real_basis_imaginary_relative_roundoff=imag_max/scale,
                    hermiticity_is_automatic_in_real_basis=True,
                    initial_state=dict(oscillator=args.oscillator_state,spin=args.spin_state),
                    tmax=args.tmax,requested_time_points=args.nt,chunk_size=args.chunk_size,
                    reduced_state_checked_every_output_time=True,
                    joint_state_checked_every=args.joint_every,
                    positivity_tolerance=args.positivity_tol,diagnostic_tolerance=args.diagnostic_tol,
                    stationarity_tolerance=args.steady_tol,
                    physical_interpretation_of_joint_operator_not_resolved_by_this_script=True,
                    diagnostics_do_not_certify_all_initial_states_or_continuous_times=True,
                    software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
                    plotting_performed=False,
                    status='running')
    meta_path = out/'run_metadata.json'
    meta_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('Parameters: '+json.dumps(p,sort_keys=True),flush=True)
    print('Original FP-QME; g is fixed during this run.',flush=True)
    print('D={}, full L={}x{}; real sparse storage={:.2f} MiB.'.format(d,d*d,d*d,sparse_bytes(B)/2**20),flush=True)
    print('Joint and reduced-state positivity are reported separately; no positivity is imposed.',flush=True)
    rows = []
    first_spin_negative = None
    first_spin_invalid = None
    first_joint_negative = None
    final_state = state0.copy()
    stop_reason = 'completed'
    sample0 = inspect_state(initial,p['Ncut'],True)
    columns = ['time']+list(sample0)
    try:
        with (out/'dynamics.csv').open('w',newline='',encoding='utf-8') as stream, \
             (out/'sigma_z.csv').open('w',newline='',encoding='utf-8') as zstream, \
             (out/'sigma_x.csv').open('w',newline='',encoding='utf-8') as xstream:
            writer = csv.DictWriter(stream,fieldnames=columns)
            zwriter = csv.writer(zstream)
            xwriter = csv.writer(xstream)
            writer.writeheader()
            zwriter.writerow(['time','sigma_z'])
            xwriter.writerow(['time','sigma_x'])
            for index,state in propagate_chunks(B,state0,times,args.chunk_size):
                if not np.isfinite(state).all():
                    stop_reason = 'nonfinite_state'
                    break
                vec = U.dot(state)
                check_joint = index%args.joint_every==0 or index==len(times)-1
                row = dict(time=float(times[index]),**inspect_state(vec,p['Ncut'],check_joint))
                rows.append(row)
                writer.writerow(row)
                zwriter.writerow([row['time'],row['sigma_z']])
                xwriter.writerow([row['time'],row['sigma_x']])
                final_state = state.copy()
                if row['spin_min_eigenvalue'] < -args.positivity_tol and first_spin_negative is None:
                    first_spin_negative = dict(time=float(times[index]),minimum_eigenvalue=row['spin_min_eigenvalue'])
                    print('Reduced-spin negativity detected: '+str(first_spin_negative),flush=True)
                spin_invalid = (not all(np.isfinite(row[k]) for k in
                                ('sigma_z','sigma_x','sigma_y','bloch_length','spin_min_eigenvalue',
                                 'spin_trace_error','spin_hermiticity_error')) or
                                row['spin_min_eigenvalue'] < -args.positivity_tol or
                                row['spin_trace_error'] > args.diagnostic_tol or
                                row['spin_hermiticity_error'] > args.diagnostic_tol or
                                row['bloch_length'] > 1.0 + 2.0*args.positivity_tol)
                if spin_invalid and first_spin_invalid is None:
                    first_spin_invalid = dict(time=float(times[index]), min_eigenvalue=row['spin_min_eigenvalue'],
                                              trace_error=row['spin_trace_error'],bloch_length=row['bloch_length'])
                    print('Invalid reduced-spin state: '+str(first_spin_invalid),flush=True)
                if check_joint and row['joint_min_eigenvalue'] < -args.positivity_tol and first_joint_negative is None:
                    first_joint_negative = dict(time=float(times[index]),minimum_eigenvalue=row['joint_min_eigenvalue'])
                    print('Joint negativity detected (reported separately): '+str(first_joint_negative),flush=True)
                if index==0 or (index+1)%args.chunk_size==0 or index==len(times)-1:
                    stream.flush()
                    zstream.flush()
                    xstream.flush()
                    print('Progress {:6.2f}% t={:9.4f}; sigma_z={:+.8f}; sigma_x={:+.8f}; min(rho_spin)={:.3e}; elapsed={:.1f}s'.format(
                        100.*(index+1)/len(times),times[index],row['sigma_z'],row['sigma_x'],row['spin_min_eigenvalue'],time.perf_counter()-started),flush=True)
                if args.stop_on_invalid_spin and first_spin_invalid is not None:
                    stop_reason = 'stopped_on_invalid_spin'
                    break
    except Exception as exc:
        metadata.update(status='failed',error=repr(exc),saved_time_points=len(rows))
        meta_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        raise
    if not rows:
        metadata.update(status='failed',error='No finite output states')
        meta_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        raise RuntimeError('No finite output states.')
    data = {key:np.asarray([row[key] for row in rows]) for key in columns}
    final_vec = U.dot(final_state)
    dr = U.dot(B.dot(final_state))
    dr_spin = partial_trace_spin(dr,p['Ncut'])
    rho_spin_final = partial_trace_spin(final_vec,p['Ncut'])
    mask_joint = np.isfinite(data['joint_min_eigenvalue'])
    tail = data['time'] >= .8*data['time'][-1]
    spin_passed = (first_spin_invalid is None and np.min(data['spin_min_eigenvalue'])>=-args.positivity_tol and
                   np.max(data['spin_trace_error'])<=args.diagnostic_tol and
                   np.max(data['spin_hermiticity_error'])<=args.diagnostic_tol)
    metadata.update(status=stop_reason,completed_requested_interval=stop_reason=='completed',
                    saved_time_points=len(rows),final_saved_time=float(data['time'][-1]),
                    first_reduced_spin_negativity=first_spin_negative,
                    first_invalid_reduced_spin=first_spin_invalid,
                    first_sampled_joint_negativity=first_joint_negative,
                    reduced_spin_checks_passed_at_sampled_times=bool(spin_passed),
                    joint_min_eigenvalue_at_checked_times=float(np.min(data['joint_min_eigenvalue'][mask_joint])),
                    joint_checked_time_points=int(mask_joint.sum()),
                    minimum_reduced_spin_eigenvalue=float(np.min(data['spin_min_eigenvalue'])),
                    maximum_spin_trace_error=float(np.max(data['spin_trace_error'])),
                    maximum_spin_hermiticity_error=float(np.max(data['spin_hermiticity_error'])),
                    maximum_bloch_length=float(np.max(data['bloch_length'])),
                    final_sigma_z=float(data['sigma_z'][-1]),
                    final_sigma_x=float(data['sigma_x'][-1]),
                    final_sigma_x_derivative=float((dr_spin[0,1]+dr_spin[1,0]).real),
                    final_sigma_z_derivative=float((dr_spin[0,0]-dr_spin[1,1]).real),
                    final_joint_derivative_frobenius_norm=float(np.linalg.norm(dr)),
                    final_spin_derivative_frobenius_norm=float(np.linalg.norm(dr_spin)),
                    final_joint_stationarity_residual_below_tolerance=bool(np.linalg.norm(dr)<=args.steady_tol),
                    final_spin_stationarity_residual_below_tolerance=bool(np.linalg.norm(dr_spin)<=args.steady_tol),
                    late_window_start=float(data['time'][tail][0]),
                    late_sigma_z_peak_to_peak=float(np.ptp(data['sigma_z'][tail])),
                    late_sigma_z_std=float(np.std(data['sigma_z'][tail])),
                    late_sigma_x_peak_to_peak=float(np.ptp(data['sigma_x'][tail])),
                    late_sigma_x_std=float(np.std(data['sigma_x'][tail])),
                    initial_steady_state_not_assumed=True,
                    numerical_seconds=time.perf_counter()-started)
    np.save(str(out/'rho_joint_last.npy'),final_vec.reshape((d,d),order='F'))
    np.save(str(out/'rho_spin_last.npy'),rho_spin_final)
    metadata.update(total_seconds=time.perf_counter()-started,process_peak_rss_bytes=peak_memory_bytes())
    metadata['relaxation'] = relaxation_all(data['time'], data['sigma_z'], args.hold_time,
                                            eligible=bool(spin_passed and stop_reason=='completed'))
    meta_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('\nReduced-spin checks passed at sampled times: {}'.format(spin_passed),flush=True)
    print('Minimum reduced-spin eigenvalue={:.8e}; maximum Bloch length={:.8g}'.format(
        metadata['minimum_reduced_spin_eigenvalue'],metadata['maximum_bloch_length']),flush=True)
    print('Joint min eigenvalue among checked points={:.8e}'.format(metadata['joint_min_eigenvalue_at_checked_times']),flush=True)
    print('Final ||d rho_spin/dt||_F={:.8e}; d<sigma_z>/dt={:.8e}'.format(
        metadata['final_spin_derivative_frobenius_norm'],metadata['final_sigma_z_derivative']),flush=True)
    print('Total {:.2f}s; peak process memory {} MiB'.format(metadata['total_seconds'],
        None if metadata['process_peak_rss_bytes'] is None else round(metadata['process_peak_rss_bytes']/2**20,1)),flush=True)
    print('Relaxation relative to zero: '+json.dumps(metadata['relaxation']),flush=True)
    print('Saved: '+str(out.resolve()),flush=True)
    return metadata


def write_manifest(tasks, stream):
    fields=['task_id','panel','case','zeta_input','epsilon','g','Delta','beta',
            'barOmega','bar_zeta','delta0','delta1','delta2','omega_eff',
            'Ncut','parameter_source']
    writer=csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for task in tasks:
        row=dict(task['parameters'])
        row.update({k:task[k] for k in ('task_id','panel','case','omega_eff','parameter_source')})
        writer.writerow({k:row[k] for k in fields})


def relaxation_one(t,z,threshold,hold_time):
    """Settling time on the sampled grid, using a symmetry-related zero target.
    The entire remainder of the saved trace must stay in band and last >= hold.
    Right-censored or insufficient-tail cases are never assigned a fictitious tau.
    """
    if len(t)==0 or not np.isfinite(z).all():
        return dict(status='invalid',tau=None,last_outside=None,candidate=None,
                    confirmed_tail=None)
    outside=np.flatnonzero(np.abs(z)>threshold)
    last=int(outside[-1]) if len(outside) else -1
    last_outside=float(t[last]) if last>=0 else None
    if last==len(t)-1:
        return dict(status='not_reached',tau=None,last_outside=last_outside,
                    candidate=None,confirmed_tail=0.0)
    candidate=float(t[last+1])
    tail=float(t[-1]-candidate)
    if tail+1e-9<hold_time:
        return dict(status='insufficient_tail',tau=None,last_outside=last_outside,
                    candidate=candidate,confirmed_tail=tail)
    return dict(status='resolved',tau=candidate,last_outside=last_outside,
                candidate=candidate,confirmed_tail=tail)

THRESHOLDS=(('0p01',0.01),('0p02',0.02),('0p05',0.05))

def relaxation_all(t,z,hold_time,eligible):
    result={}
    for label,threshold in THRESHOLDS:
        if eligible:
            rec=relaxation_one(t,z,threshold,hold_time)
        else:
            rec=dict(status='invalid_or_incomplete',tau=None,last_outside=None,
                     candidate=None,confirmed_tail=None)
        rec['threshold']=threshold
        rec['hold_time']=hold_time
        result[label]=rec
    return result

def eigenlevel_diagnostics(p):
    """Independent effective H spectrum, NOT used for FP-QME propagation."""
    N=p['Ncut']; w=math.sqrt(p['barOmega']**2-p['bar_zeta']**2/4.0)
    geff=p['g']*(1.0+p['delta2']/2.0)*math.sqrt(p['barOmega']/w)
    a=np.diag(np.sqrt(np.arange(1,N,dtype=float)),1)
    sz=np.kron(np.eye(N),np.diag([1.,-1.]))
    sx=np.kron(np.eye(N),np.array([[0.,1.],[1.,0.]]))
    h=(w*np.kron(np.diag(np.arange(N,dtype=float)),np.eye(2)) +
       p['epsilon']*sz/2.0 + p['Delta']*sx/2.0 +
       geff*np.kron(a+a.T,np.diag([1.,-1.])))
    e,v=np.linalg.eigh(h)
    # Common energy shift does not affect gaps; these E_n omit scalar E0.
    rec=dict(omega_eff=w,g_eff=geff)
    for j in range(min(6,len(e))):
        rec['E'+str(j)]=float(e[j])
    for j in (0,2,4):
        rec['gap'+str(j)+str(j+1)] = float(e[j+1]-e[j]) if j+1<len(e) else None
        rec['sz_matrix_element_'+str(j)+str(j+1)] = (
            float(abs(v[:,j].conj().dot(sz.dot(v[:,j+1])))) if j+1<len(e) else None)
    return rec

def read_csv_cols(path,keys):
    with path.open('r',newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or not set(keys).issubset(reader.fieldnames):
            raise ValueError('CSV headers mismatch in '+str(path))
        rows=[[float(row[key]) for key in keys] for row in reader]
    return np.asarray(rows,dtype=float).reshape((-1,len(keys)))

def summarize_case(task,folder,args):
    p=task['parameters']
    r=dict(task_id=task['task_id'],g=p['g'],case=task['case'],source=str(folder) if folder else '',
           ncut=p['Ncut'],status='missing',detail='',completed=False,
           points=0,t_final=None,delta_t=None,sigma_z_final=None,sigma_x_final=None,
           sigma_z_tail_mean=None,sigma_z_tail_peak_to_peak=None,
           sigma_x_tail_mean=None,spin_min_eigenvalue=None,spin_trace_error_max=None)
    r.update(eigenlevel_diagnostics(p))
    metrics=relaxation_all([],[],args.hold_time,eligible=False)
    if folder is not None:
        try:
            meta=json.loads((folder/'run_metadata.json').read_text(encoding='utf-8'))
            # Compare all physical inputs, including Ncut and initial state.
            for key,val in p.items():
                if meta['parameters'][key]!=val:
                    raise ValueError('Parameter mismatch: '+key)
            if meta.get('initial_state')!=dict(oscillator='vacuum',spin='up'):
                raise ValueError('Initial-state mismatch')
            if meta.get('generator_revision')!=GENERATOR_REVISION:
                raise ValueError('Generator revision mismatch')
            r['status']=str(meta.get('status','unknown'))
            ztable=read_csv_cols(folder/'sigma_z.csv',('time','sigma_z'))
            xtable=read_csv_cols(folder/'sigma_x.csv',('time','sigma_x'))
            d=read_csv_cols(folder/'dynamics.csv',
                  ('time','sigma_z','sigma_x','spin_min_eigenvalue',
                   'spin_trace_error','spin_hermiticity_error','bloch_length'))
            if len(d)==0: raise ValueError('No saved rows')
            t,z,x,emin,tr,herm,bloch=d.T
            r.update(points=len(t),t_final=float(t[-1]),sigma_z_final=float(z[-1]),
                       sigma_x_final=float(x[-1]))
            if not np.isfinite(d).all():
                raise ValueError('Nonfinite reduced-spin data')
            if (np.min(emin)<-args.positivity_tol or np.max(tr)>args.diagnostic_tol or
                np.max(herm)>args.diagnostic_tol or np.max(bloch)>1.0+2*args.positivity_tol or
                np.max(np.abs(z))>1.0+args.diagnostic_tol or np.max(np.abs(x))>1.0+args.diagnostic_tol):
                r['status']='invalid_spin'
                raise ValueError('Reduced-spin check failed')
            if (not np.array_equal(ztable,d[:,:2]) or
                not np.array_equal(xtable,d[:,[0,2]])):
                raise ValueError('Separate observable CSVs differ from dynamics.csv')
            if r['status']!='completed' or not meta.get('completed_requested_interval'):
                raise ValueError('Incomplete trajectory')
            if meta.get('reduced_spin_checks_passed_at_sampled_times') is not True:
                raise ValueError('Original reduced-spin checks not passed')
            if len(t)!=meta['requested_time_points']:
                raise ValueError('Saved point count mismatch')
            expected=np.linspace(0.,float(meta['tmax']),int(meta['requested_time_points']))
            if not np.allclose(t,expected,rtol=0,atol=1e-9*max(1.,float(t[-1]))):
                raise ValueError('Time grid mismatch')
            dt=float(t[1]-t[0])
            tail=t>=max(0.,t[-1]-args.hold_time)
            r.update(completed=True,delta_t=dt,
                     sigma_z_tail_mean=float(np.mean(z[tail])),
                     sigma_z_tail_peak_to_peak=float(np.ptp(z[tail])),
                     sigma_x_tail_mean=float(np.mean(x[tail])),
                     spin_min_eigenvalue=float(np.min(emin)),spin_trace_error_max=float(np.max(tr)))
            metrics=relaxation_all(t,z,args.hold_time,eligible=True)
        except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
            if r['status']=='completed': r['status']='invalid_or_incomplete'
            r['detail']=str(e)
    for label,_ in THRESHOLDS:
        info=metrics[label]
        for key in ('status','tau','last_outside','candidate','confirmed_tail'):
            r['relax_'+key+'_'+label]=info[key]
    return r

def candidate_for_task(task,args):
    options=[]
    for root in [args.output_root]+args.extra_root:
        folder=root/task['case']
        if folder.is_dir(): options.append(folder)
    # Optionally reuse the identical Fig.1(c) g=1 and g=2.5 runs from job 15932.
    # Full metadata/CSV checks are still applied.
    if args.reuse_old_root is not None and task['parameters']['g'] in (1.0,2.5):
        name='fig1c_g1p0' if task['parameters']['g']==1.0 else 'fig1c_g2p5'
        folder=args.reuse_old_root/name
        if folder.is_dir(): options.append(folder)
    if not options: return None
    # Prefer the longest requested trajectory; favor new scan roots on tie.
    # If the longest run fails, report its failure rather than silently select short data.
    def requested_duration(folder):
        try:
            meta=json.loads((folder/'run_metadata.json').read_text(encoding='utf-8'))
            return float(meta['tmax'])
        except (OSError,ValueError,KeyError,TypeError):
            return -1.0
    return max(options,key=requested_duration)

def summarize(tasks,args):
    args.output_root.mkdir(parents=True,exist_ok=True)
    records=[]
    for task in tasks:
        folder=candidate_for_task(task,args)
        rec=summarize_case(task,folder,args)
        records.append(rec)
        print('ID {:2d}, g={:.2f}: {:24s} tau_01={} ({})'.format(
              rec['task_id'],rec['g'],rec['status'],rec['relax_tau_0p01'],rec['relax_status_0p01']))
    out=args.output_root/'relaxation_scan_summary.csv'
    fields=list(records[0])
    # Include all field names even for small (testing) Ncut.
    for rec in records:
        for key in rec:
            if key not in fields: fields.append(key)
    with out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(records)
    print('Saved summary: '+str(out))
    print('Completed valid spin traces: {}/{}'.format(
          sum(x['completed'] for x in records),len(records)))
    print('Resolved 0.01 relaxation times: {}/{}'.format(
          sum(x['relax_status_0p01']=='resolved' for x in records),len(records)))
    return records

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--task-id',type=int,choices=range(len(G_LIST)))
    modes.add_argument('--list',action='store_true',help='Print scan manifest')
    modes.add_argument('--summarize',action='store_true',help='Validate all raw results and collect tau and effective gaps')
    parser.add_argument('--ncut',type=int,default=100)
    parser.add_argument('--tmax',type=float,default=T_MAX)
    parser.add_argument('--nt',type=int,default=N_TIMES)
    parser.add_argument('--chunk-size',type=int,default=CHUNK_SIZE)
    parser.add_argument('--joint-every',type=int,default=CHECK_JOINT_EVERY)
    parser.add_argument('--positivity-tol',type=float,default=1e-9)
    parser.add_argument('--diagnostic-tol',type=float,default=1e-8)
    parser.add_argument('--steady-tol',type=float,default=1e-6)
    parser.add_argument('--hold-time',type=float,default=100.0,
                        help='Minimum observed duration after entering the band')
    parser.add_argument('--stop-on-invalid-spin',action='store_true')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--output-root',type=Path,default=Path('gscan_results'))
    parser.add_argument('--extra-root',type=Path,action='append',default=[],
                        help='Optional additional root from longer runs (repeatable)')
    parser.add_argument('--reuse-old-root',type=Path,default=None,
                        help='Optional results_15932 root containing identical Fig.1(c) g=1 and 2.5')
    args=parser.parse_args(argv)
    args.oscillator_state='vacuum'
    args.spin_state='up'
    if (args.ncut<3 or not (0<args.tmax<float('inf')) or args.nt<2 or
        args.chunk_size<1 or args.joint_every<1 or args.threads<1 or
        not (0<args.hold_time<float('inf')) or
        not (0<=args.positivity_tol<float('inf')) or
        not (0<=args.diagnostic_tol<float('inf')) or
        not (0<=args.steady_tol<float('inf'))):
        parser.error('Invalid numerical controls')
    tasks=build_tasks(args.ncut)
    if args.list:
        write_manifest(tasks,sys.stdout)
        return 0
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]=str(args.threads)
    global np,sp,scipy,expm_multiply
    import numpy as np
    if args.summarize:
        summarize(tasks,args)
        return 0
    import scipy
    import scipy.sparse as sp
    from scipy.sparse.linalg import expm_multiply
    args.task=tasks[args.task_id]
    args.output_dir=args.output_root/args.task['case']
    p=args.task['parameters']
    validate_parameters(p)
    print('Starting task {}, g={:.2f}'.format(args.task_id,p['g']),flush=True)
    result=run_dynamics(p,args)
    return 0 if (result.get('completed_requested_interval') and
                 result.get('reduced_spin_checks_passed_at_sampled_times')) else 1

if __name__=='__main__':
    sys.exit(main())

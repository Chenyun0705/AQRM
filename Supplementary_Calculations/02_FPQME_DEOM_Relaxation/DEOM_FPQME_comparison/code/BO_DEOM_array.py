import numpy as np
import sympy as sp
import itertools
import json
from deom import benchmark, convert, decompose_spe, complex_2_json, init_qmd
import sys
import time
import subprocess
import os


# for npsd, lmax, ferr, dt in itertools.product(
#     [1],  # npsd展开极点
#     [100],  # lmax截断层数
#     [1e-10],  # ferr
#     # [1.0],  # gam,eta
#     [0.01]  # dt
# ):
#     nmod = 1
#     temp = 0.1
#     beta = 1 / temp
#     OMG = 50

#     # w_sp, eta_sp, gamma_sp, beta_sp = sp.symbols(
#     #     r"\omega, \eta, \gamma, \beta", real=True)

#     # phixx_sp = 2 * eta_sp * gamma_sp / (gamma_sp - sp.I * w_sp)
#     # spe_vib_sp = phixx_sp
#     # sp_para_dict = {eta_sp: eta, gamma_sp: gam}
#     # condition_dict = {}
#     # para_dict = {'beta': beta}
#     # etal, etar, etaa, expn = decompose_spe(spe_vib_sp, w_sp, sp_para_dict, para_dict,
#     #                                        condition_dict, npsd)



#     # #  BO谱中数据
#     # omega_1  = 0.5
#     # eta_1 = 4.0

#     # w_sp,  Omega_sp, lambda_sp, gamma_sp, eta_sp = sp.symbols(
#     #     r"\omega, \Omega, \lambda, \gamma, \eta", real=True)
#     # # phixx_sp =  Omega_sp / (Omega_sp**2 - w_sp**2 - sp.I * w_sp * ( eta_sp * gamma_sp/(gamma_sp - sp.I * w_sp)))
#     # phixx_sp =  Omega_sp / (Omega_sp**2 - w_sp**2 - sp.I * w_sp *  eta_sp  )
#     # # phixx_sp1 = Omega_sp * w_sp * zeta_sp / ((Omega_sp**2 - w_sp**2 )**2 +  w_sp * zeta_sp)
#     # spe_vib_sp = phixx_sp

#     # condition_dict = {}
#     # para_dict = {'beta': beta}
#     # sp_para_dict = {Omega_sp: omega_1, eta_sp: eta_1}
#     # condition_dict = {}
#     # para_dict = {'beta': beta}

#     # etal, etar, etaa, expn = decompose_spe(spe_vib_sp, w_sp, sp_para_dict, para_dict,
#     #                                         condition_dict, npsd)    
    
#     #参数
#     wb = 0.5
#     lamb = 0.1
#     gamma = 10
#     w_sp,  gamma_sp, beta_sp ,wb_sp, lambda_sp = sp.symbols(
#         r"\omega, \gamma, \beta, \w, \lambda", real=True)
#     # 谱的形式
#     # phixx_sp = wb_sp/(wb_sp *wb_sp - w_sp*w_sp -sp.I * w_sp *( 2 * sp.I * wb_sp *lambda_sp / (w_sp+sp.I *gamma_sp)))
#     phixx_sp = wb_sp/(wb_sp *wb_sp - w_sp*w_sp -sp.I * w_sp *( 2 * sp.I * gamma_sp *lambda_sp / (w_sp+sp.I *gamma_sp)))
#     # phixx_sp = wb_sp/(wb_sp *wb_sp - w_sp*w_sp -sp.I * w_sp *( 2 *wb_sp *lambda_sp / gamma_sp))
#     spe_vib_sp = phixx_sp
#     # 谱密度中参数的值
#     sp_para_dict = {wb_sp: wb, gamma_sp: gamma, lambda_sp: lamb}
#     condition_dict = {}
#     # 温度参数
#     para_dict = {'beta': beta}
#     #判断lamb减小
#     # lamb_list = [1.00]
#     # for lamb in lamb_list:
#         # base_dir = r"D:\中科大\Python\1231\LSM-result-new-260407"  # 替换为你的实际绝对路径
#         # base_dir = "/home/adrian0705/moscal2.0-main/test/LSM-result-new-260407"
#         # etal = np.loadtxt(os.path.join(base_dir, f"etal-lamb-{lamb:.2f}-npsd-{npsd:.1f}"), dtype=complex)
#         # etar = np.loadtxt(os.path.join(base_dir, f"etar-lamb-{lamb:.2f}-npsd-{npsd:.1f}"), dtype=complex)
#         # etaa = np.loadtxt(os.path.join(base_dir, f"etaa-lamb-{lamb:.2f}-npsd-{npsd:.1f}"), dtype=complex)
#         # expn = np.loadtxt(os.path.join(base_dir, f"expn-lamb-{lamb:.2f}-npsd-{npsd:.1f}"), dtype=complex)
#         # etal, etar, etaa, expn = decompose_spe(spe_vib_sp, w_sp, sp_para_dict, para_dict,
#         #                                         condition_dict, npsd)
#     etal, etar, etaa, expn = decompose_spe(spe_vib_sp, w_sp, sp_para_dict, para_dict,
#                                                 condition_dict, npsd)
#     print("etaa", etaa)
    
#     print("expn", expn)
#     print("etal", etal)
#     print("etar", etar)   




     
#12.23要替换的部分2
    # # etaa = np.ones_like(etaa) * 2
    # mode = np.zeros_like(expn, dtype=int)
    # beta = para_dict['beta']

    # rho0 = np.zeros((2, 2), dtype=complex)
    # rho0[0, 0] = 1
    # rho0[1, 1] = 0

    # delta = 0.5
    # eps = 1.0
    # g = 1.5
    # hams = np.zeros((2, 2), dtype=complex)
    # hams[0, 0] = delta/2
    # hams[0, 1] = eps/2
    # hams[1, 0] = eps/2
    # hams[1, 1] = -delta/2
    # print("hams", hams)
    # qmds = np.zeros((nmod, 2, 2), dtype=complex)
    # qmds[0, 0, 0] = g
    # qmds[0, 1, 1] = -g
    # print("Q", qmds)
    # nmax = 1000000
    # u = 1.0
    # v=0.5    #验证\lamb的变化，固定v=0.5
    
    # sdip = np.zeros((nmod, 2, 2), dtype=float)
    # pdip = np.zeros((nmod, 2, 2), dtype=float)
    # bdip = np.ones(nmod * len(expn), dtype=float)
    
    # sdip[0, 0, 0] = u
    # sdip[0, 1, 1] = -u
    
    # pdip[0, 0, 0] = u*v
    # pdip[0, 1, 1] = -u*v


    # json_init = {
    #     "nmax": nmax,
    #     "lmax": lmax,
    #     "ferr": ferr,
    #     "filter": True,
    #     "nind": len(expn),
    #     "nmod": nmod,
    #     "equilibrium": {
    #         "sc2": False,
    #         "dt-method": True,
    #         "ti": 0,
    #         "tf": 200,
    #         "dt": dt,
    #         "backup": True,
    #     },
    #     "expn": complex_2_json(expn),
    #     "ham1": complex_2_json(hams),
    #     "coef_abs": complex_2_json(etaa),
    #     "read_rho0": True,
    #     "rho0": complex_2_json(rho0),
    #     "spectrum": True,
    #     "spectrum-data": {
    #         "dipole": {
    #             "sdip_cub": complex_2_json(sdip),
    #             "bdip1_cub": complex_2_json(bdip),
    #         },
    #         "dipole1": {
    #             "sdip_cub": complex_2_json(sdip),
    #             "bdip1_cub": complex_2_json(bdip),
    #         },
    #         "if-time": True,
    #         "time": {
    #             "Hei": False,
    #             "noise": False,
    #             "ti": 0,
    #             "tf": 500,
    #             "dt": dt,
    #             "lcr": 'l',
    #             "filter_ferr": ferr,
    #         },
    #         "file": "prop-pol-1.dat",
    #     },
    # }

    # init_qmd(json_init, qmds, qmds, mode, 2, etaa, etal, etar)

    # init_qmd(json_init["spectrum-data"]["dipole"],
    #          pdip, pdip, mode, 2, etaa, etal, etar)
    # init_qmd(json_init["spectrum-data"]["dipole1"],
    #          pdip, pdip, mode, 2, etaa, etal, etar)



    # # magic_str = 'lmax-{}-g-{:.1f}-u-{:.1f}-v-{:.2f}-delta-{:.1f}-Z'.format(lmax,g,u,v,delta)
    # magic_str = 'lmax-{}-g-{:.1f}-u-{:.1f}-v-{:.2f}-lamb-{:.1f}-delta-{:.1f}-Z'.format(lmax,g,u,v,lamb,delta)
    # with open('input.json', 'w') as f:
    #     json.dump(json_init, f, indent=4, default=convert)
    # cmd = r'export OMP_NUM_THREADS={}'.format(
    #     8 if len(sys.argv) == 1 else sys.argv[1])
    # # cmd += '&&' + r'$JEMALLOCPATH  ../code/bose_chem_2.out'
    # cmd += '&&' + r'$JEMALLOCPATH  ../bose_chem_2.out'
    # start_time = time.time()
    # with open('out-{}'.format(magic_str), "w") as outfile:
    #     result = subprocess.run(cmd, shell=True, stdout=outfile)

    # #该文件名字
    # cmd = r'mv prop-rho-eq.dat ./result-z/prop-rho-{}.dat;'.format(magic_str)   ##_nocross
    # cmd += r'mv prop-pol-1.dat ./result-z/prop-pol-{}.dat;'.format(magic_str)#
    # result = subprocess.call(cmd, shell=True)

    # print("total time:", time.time() - start_time)
    
    
    #12.23替换部分1
for npsd, lmax, ferr, dt in itertools.product(
    [2],       # Padé展开极点数
    [100],     # DEOM截断层数
    [1e-10],   # 过滤阈值
    [0.01]     # 时间步长
):
    nmod = 1
    temp = 1.0
    beta = 1 / temp
    OMG = 50

    # 标准BO谱参数
    omega_1 = 1.0
    eta_1 = 1.0

    w_sp, Omega_sp, eta_sp = sp.symbols(
        r"\omega, \Omega, \eta", real=True)

    # BO响应函数
    phixx_sp = Omega_sp / (
        Omega_sp**2 - w_sp**2
        - sp.I * w_sp * eta_sp
    )

    spe_vib_sp = phixx_sp

    sp_para_dict = {
        Omega_sp: omega_1,
        eta_sp: eta_1
    }

    condition_dict = {}
    para_dict = {'beta': beta}

    etal, etar, etaa, expn = decompose_spe(
        spe_vib_sp, w_sp, sp_para_dict,
        para_dict, condition_dict, npsd
    )

    print("etaa", etaa)
    print("expn", expn)
    print("etal", etal)
    print("etar", etar)

    
    #替换的第二部分
    import os
    import shlex
    from pathlib import Path

    mode = np.zeros_like(expn, dtype=int)
    beta = para_dict['beta']

    # ==================== 扫描参数 ====================

    g_values = [0.5, 1.0, 1.2, 1.3, 1.34, 1.4, 1.5, 2.0, 2.5]
    g_list = [g_values[int(os.environ["SLURM_ARRAY_TASK_ID"])]]

    delta = 0.0       # 文章中的偏置 epsilon
    eps = 5.0         # 文章中的隧穿项 Delta
    tmax = 1500.0
    nmax = 1000000

    executable = Path("../bose_2.out").resolve()

    if not executable.is_file():
        raise FileNotFoundError(executable)

    for g_paper in g_list:

        # 耦合强度换算
        g = np.sqrt(2) * g_paper

        # ==================== 初态 ====================

        rho0 = np.zeros((2, 2), dtype=complex)
        rho0[0, 0] = 1.0

        # ==================== 体系哈密顿量 ====================

        hams = np.zeros((2, 2), dtype=complex)

        hams[0, 0] = delta / 2
        hams[1, 1] = -delta / 2
        hams[0, 1] = eps / 2
        hams[1, 0] = eps / 2

        # ==================== 耦合算符 ====================

        qmds = np.zeros((nmod, 2, 2), dtype=complex)

        qmds[0, 0, 0] = g
        qmds[0, 1, 1] = -g

        print("g_paper =", g_paper)
        print("g_DEOM =", g)
        print("hams =", hams)
        print("Q =", qmds)

        # ==================== DEOM 输入 ====================

        json_init = {
            "nmax": nmax,
            "lmax": lmax,
            "ferr": ferr,
            "filter": True,
            "nind": len(expn),
            "nmod": nmod,

            "equilibrium": {
                "sc2": False,
                "dt-method": True,
                "ti": 0,
                "tf": tmax,
                "dt": dt,
                "backup": True,
            },

            "expn": complex_2_json(expn),
            "ham1": complex_2_json(hams),
            "coef_abs": complex_2_json(etaa),
            "read_rho0": True,
            "rho0": complex_2_json(rho0),
        }

        init_qmd(
            json_init, qmds, qmds,
            mode, 2, etaa, etal, etar
        )

        # ==================== 文件命名 ====================

        magic_str = (
            f'BO-Omega-{omega_1:.2f}'
            f'-zeta-{eta_1:.2f}'
            f'-beta-{beta:.2f}'
            f'-epsilon-{delta:.2f}'
            f'-Delta-{eps:.2f}'
            f'-g-{g_paper:.2f}'
            f'-npsd-{npsd}'
            f'-lmax-{lmax}'
            f'-dt-{dt}'
            f'-tmax-{tmax}'
        )

        result_dir = Path("result-bo-scan") / magic_str

        result_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        with open(result_dir / "input.json", "w") as f:
            json.dump(
                json_init, f,
                indent=4, default=convert
            )

        # ==================== 调用 DEOM ====================

        threads = 8 if len(sys.argv) == 1 else int(sys.argv[1])

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(threads)

        cmd = '$JEMALLOCPATH ' + shlex.quote(str(executable))

        start_time = time.time()

        with open(result_dir / "out.log", "w") as outfile:
            subprocess.run(
                cmd,
                shell=True,
                cwd=result_dir,
                env=env,
                stdout=outfile,
                stderr=subprocess.STDOUT,
                check=False
            )

        if not (result_dir / "prop-rho-eq.dat").is_file():
            raise RuntimeError("未找到动力学输出文件")

        print("Finished:", magic_str)
        print("Total time:", time.time() - start_time)

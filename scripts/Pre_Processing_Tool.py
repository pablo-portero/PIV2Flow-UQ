#################################################################################
####                       POST PROCESSING TOOL                              ####
#################################################################################

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import rc, rcParams
import glob, re, math
import h5py
import torch.nn.functional as F
import random




rc('text', usetex=True)
rc('font', family='serif')

#############################################
##     Organize Folders and other Stuf     ##
#############################################

# Choose dataset to create
create_dataset = "Test"  # NN1, NN2, Test
base_dir = os.path.expanduser("...")

if create_dataset == "NN1":
    bases_dir = os.path.expanduser("...")  
    samples_dir    = os.path.join(base_dir, "dataset_train/CASE1")   
    file_indices = list(range(280000, 21770001, 10000)) # training dataset_NN1
elif create_dataset == "NN2":
    bases_dir = os.path.expanduser("...")
    samples_dir     = os.path.join(base_dir, "dataset_train/CASE1") 
    file_indices = list(range(21780000, 43300001, 10000))  # training dataset_NN2
elif create_dataset == "Test":
    bases_dir = os.path.expanduser("...")
    samples_dir     = os.path.join(base_dir, "dataset_test/CASE1") 
    file_indices = list(range(43300000, 46680001, 10000))  # training dataset_test



#########################################################
###       3D INCOMPRESIBLE CHANNEL FLOW SETTUP        ###   
#########################################################
R_specific = 287.058                                        # Specific gas constant
gamma_0    = 1.4                                            # Heat capacity ratio
c_p        = gamma_0*R_specific/( gamma_0 - 1.0 )           # Isobaric heat capacity
delta      = 1.0                                            # Channel half-height
Re_tau     = 180.0                                          # Friction Reynolds number
Ma         = 3.0e-1                                         # Mach number
Pr         = 0.71                                           # Prandtl number
rho_0      = 1.0                                            # Reference density
u_tau      = 1.0                                            # Friction velocity
tau_w      = rho_0*u_tau*u_tau                              # Wall shear stress
mu         = rho_0*u_tau*delta/Re_tau                       # Dynamic viscosity 
nu         = u_tau*delta/Re_tau                             # Kinematic viscosity 
kappa      = c_p*mu/Pr                                      # Thermal conductivity        
Re_b       = pow( Re_tau/0.09, 1.0/0.88 )                   # Bulk (approximated) Reynolds number
u_b        = nu*Re_b/( 2.0*delta )                          # Bulk (approximated) velocity
P_0        = rho_0*u_b*u_b/( gamma_0*Ma*Ma )                # Reference pressure
T_0        = P_0/( rho_0*R_specific )                       # Reference temperature
L_x        = 4.0*np.pi*delta                                # Streamwise length
L_y        = 2.0*delta                                      # Wall-normal height
L_z        = 4.0*np.pi*delta/3.0                            # Spanwise width
kappa_vK   = 0.41;                                          # von Kármán constant

#########################################################
###               EXPERIMENTAL SETTUP                 ###
#########################################################
# Hurtan: Delta_std = 10 um; delta_exp = D_h/2 = 175 um
Delta_std  = 10e-6
delta_exp  = 175e-6
delta_comp = delta
Delta_vec  = (Delta_std / delta_exp) * delta_comp

Cases = {
    "1": dict(sigma_u_phys=0.0116, p_missing=0.05), 
    "2": dict(sigma_u_phys=0.0450, p_missing=0.15),   
}

Sample_Cases = {
    k: os.path.join(samples_dir, f"CASE{k}") for k in Cases
}

######################################################
##          i) Read mesh                            ##
######################################################
mesh_path = os.path.join(bases_dir, "3d_turbulent_channel_flow-MESH.h5")
with h5py.File(mesh_path, 'r') as data_file:
    x_data = data_file["x"][0, 0, :].astype(np.float64)   # (Nx,)
    y_data = data_file["y"][0, :, 0].astype(np.float64)   # (Ny,)
    z_data = data_file["z"][:, 0, 0].astype(np.float64)   # (Nz,)

# Uniform grid in x axis
delta_x = float(x_data[2]-x_data[1])


######################################################
##          i) Open Multiple Data Files             ##
###################################################### 
for Case, cfg in Cases.items():

    sigma_u_phys   = cfg["sigma_u_phys"]
    p_missing      = cfg["p_missing"]

    data_files = [f"3d_turbulent_channel_flow_{i}-DATA.h5" for i in file_indices]

    for i in file_indices:
        snapshot_idx = i
        file_name = f"3d_turbulent_channel_flow_{i}-DATA.h5"
        file_path = os.path.join(bases_dir, file_name)
        print(f"Loading data: {file_name}")

        with h5py.File(file_path, 'r') as data_file:
            u_data = data_file['u_data'][:,:,:] # [N_z, N_y, N_x]
            v_data = data_file['v_data'][:,:,:]
            w_data = data_file['w_data'][:,:,:]
            p_data = data_file['p_data'][:,:,:]


            num_points_x  = u_data[0,0,:].size
            num_points_y  = u_data[0,:,0].size
            num_points_z  = u_data[:,0,0].size
            num_points_xz = num_points_x * num_points_z

        ######################################################
        ##         ii) 2D Slices in XY of velocities        ##
        ######################################################
        # DNS DATA
        u_DNS_input = u_data[num_points_z//2,:,:]  #[]
        v_DNS_input = v_data[num_points_z//2,:,:]
        w_DNS_input = w_data[num_points_z//2,:,:]

        u_DNS_RHEA = u_DNS_input

        ############################################
        ###      0)   Temporal Resolution        ###
        ############################################
        i_plus = i + 100000
        file_name_plus = f"3d_turbulent_channel_flow_{i_plus}-DATA.h5"
        file_path_plus = os.path.join(bases_dir, file_name_plus)

        if os.path.exists(file_path_plus):
            with h5py.File(file_path_plus, "r") as data_file:
                u_data_plus = data_file["u_data"][:, :, :]
                v_data_plus = data_file["v_data"][:, :, :]
                w_data_plus = data_file["w_data"][:, :, :]

            u_DNS_input = 0.85*u_DNS_input + 0.15*u_data_plus[num_points_z//2, :, :]
            v_DNS_input = 0.85*v_DNS_input + 0.15*v_data_plus[num_points_z//2, :, :]
            w_DNS_input = 0.85*w_DNS_input + 0.15*w_data_plus[num_points_z//2, :, :]
        else:
            print(f"[WARN] No existe el +100000: {file_name_plus} -> salto promedio temporal")

        

        
        ############################################
        ###      1)   Interrogation windows      ###
        ############################################
        u_filtered = u_DNS_input.astype(np.float32).copy()
        v_filtered = v_DNS_input.astype(np.float32).copy()
        w_filtered = w_DNS_input.astype(np.float32).copy()

        ############################################
        ###        2) Vector spacing (Delta_vec) ###
        ############################################
        u_IW = u_filtered
        v_IW = v_filtered
        w_IW = w_filtered

        ############### X stride ##############
        x_idx = [0]
        x_last = float(x_data[0])

        for i in range(1, num_points_x):
            if float(x_data[i] - x_last) >= float(Delta_vec):
                x_idx.append(i)
                x_last = float(x_data[i])

        # make sure that the las point fits
        if x_idx[-1] != num_points_x - 1:
            x_idx.append(num_points_x - 1)


        ############### Y low resolution ###############
        y_idx = [0]
        y_last = float(y_data[0])

        for j in range(1, num_points_y):
            if float(y_data[j] - y_last) >= float(Delta_vec):
                y_idx.append(j)
                y_last = float(y_data[j])

        # make sure that the las point fits
        if y_idx[-1] != num_points_y - 1:
            y_idx.append(num_points_y - 1)

        ############### Build the LR field ###############
        u_LR = u_IW[np.ix_(y_idx, x_idx)]
        v_LR = v_IW[np.ix_(y_idx, x_idx)]
        w_LR = w_IW[np.ix_(y_idx, x_idx)]

        U_SpatialResolution = u_LR

        # Save the cords pro si aca
        x_LR = x_data[x_idx]
        y_LR = y_data[y_idx]

        ############################################################
        #####################  3) GAUSSIAN NOISE  ##################
        ############################################################

        noise_mode  = "relative_mean"      # or "absolute" 

        noise_sigma = sigma_u_phys / u_tau #  N(0,0.05^2) en


        if noise_sigma > 0.0:
            if noise_mode == "absolute":
                sig_u = noise_sigma
                sig_v = noise_sigma
                sig_w = noise_sigma
            elif noise_mode == "relative_mean":
                sig_u = noise_sigma * float(np.mean(u_LR))
                sig_v = noise_sigma * float(np.mean(v_LR))
                sig_w = noise_sigma * float(np.mean(w_LR))
            else:
                raise ValueError("noise_mode must be 'absolute'")
            
            noise = sig_u * np.random.randn(*u_LR.shape).astype(np.float32)

            u_LR = u_LR + sig_u * noise
            v_LR = v_LR + sig_v * np.random.randn(*v_LR.shape).astype(np.float32)
            w_LR = w_LR + sig_w * np.random.randn(*w_LR.shape).astype(np.float32)

            u_NoiseLR = u_LR
         
    

       

        ############################################################
        #######################  4) MISSING MASK  ##################
        ############################################################

        block_frac  = 0.7      # Block Making, higher number more block-wise 
        min_block_y = 2        # Minimum Block Size Y
        min_block_x = 2        # Minimum Block Size X
        max_block_y = 8        # Maximum Block Size Y
        max_block_x = 16       # Maximum Block Size x

        H, W = u_LR.shape
        N_total = H * W
        target_missing = int(round(p_missing * N_total))

        mask_LR = np.ones((H, W), dtype=np.float32)

        if target_missing > 0:

            # Block Masking
            target_block_missing = int(round(block_frac * target_missing))
            missing_now = 0


            max_iters = 10000
            it = 0
            while (missing_now < target_block_missing) and (it < max_iters):
                it += 1

                bh = np.random.randint(min_block_y, max_block_y + 1)
                bw = np.random.randint(min_block_x, max_block_x + 1)

                # Random Positions 
                y0 = np.random.randint(0, max(1, H - bh + 1))
                x0 = np.random.randint(0, max(1, W - bw + 1))
                y1 = min(H, y0 + bh)
                x1 = min(W, x0 + bw)

                # Counter how many missing blocks adds
                before = int(np.sum(mask_LR[y0:y1, x0:x1] == 0.0))
                mask_LR[y0:y1, x0:x1] = 0.0
                after  = int(np.sum(mask_LR[y0:y1, x0:x1] == 0.0))
                missing_now += (after - before)

            # Complete the other percentage with random masking
            missing_total_now = int(np.sum(mask_LR == 0.0))
            remaining = target_missing - missing_total_now

            if remaining > 0:
                valid_flat = np.flatnonzero(mask_LR.ravel() == 1.0)
                if valid_flat.size > 0:
                    pick = np.random.choice(valid_flat,
                                            size=min(remaining, valid_flat.size),
                                            replace=False)
                    mask_LR.ravel()[pick] = 0.0

        # Aplicar missing con 0
        u_LR = u_LR * mask_LR
        v_LR = v_LR * mask_LR
        w_LR = w_LR * mask_LR

        u_Mask = u_LR
        Mask_Missing = mask_LR


        ############################################################
        #######################  4) Boundary Layer  ##################
        ############################################################
        yplus_cut = 20.0
        dist_to_wall_LR = np.minimum(y_LR, 2.0*delta - y_LR)
        y_plus_LR = dist_to_wall_LR * Re_tau / delta
        keep_y_lr = (y_plus_LR >= yplus_cut)
        keep_lr_2d = keep_y_lr[:, None]

        mask_LR = mask_LR * keep_lr_2d.astype(np.float32)
        u_LR = u_LR * keep_lr_2d
        v_LR = v_LR * keep_lr_2d
        w_LR = w_LR * keep_lr_2d





        ############################################
        ###      5) Upsample (NEAREST)           ###
        ############################################
        mask_LR_t = torch.from_numpy(mask_LR.astype(np.float32))[None, None, :, :]
        mask_up   = F.interpolate(mask_LR_t, size=(num_points_y, num_points_x), mode="nearest").squeeze().numpy()

        u_LR_t = torch.from_numpy(u_LR.astype(np.float32))[None, None, :, :]
        u_up   = F.interpolate(u_LR_t, size=(num_points_y, num_points_x), mode="nearest").squeeze().numpy()

        v_LR_t = torch.from_numpy(v_LR.astype(np.float32))[None, None, :, :]
        v_up   = F.interpolate(v_LR_t, size=(num_points_y, num_points_x), mode="nearest").squeeze().numpy()

        w_LR_t = torch.from_numpy(w_LR.astype(np.float32))[None, None, :, :]
        w_up   = F.interpolate(w_LR_t, size=(num_points_y, num_points_x), mode="nearest").squeeze().numpy()

        u_PIV_input = u_up
        v_PIV_input = v_up
        w_PIV_input = w_up


        # #########################################################
        # ######                6) PLOT               ###### 
        # #########################################################
        # snapshot_to_plot = 43300000

        # if snapshot_idx == snapshot_to_plot:
        #     out_dir = Sample_Cases[Case]
        #     plots_dir = os.path.expanduser("~/Members/Pablo/Paper2_Pablo/Plots/Inkscape")
        #     os.makedirs(plots_dir, exist_ok=True)

        #     X, Y = np.meshgrid(x_data, y_data)
        #     Xlr, Ylr = np.meshgrid(x_LR, y_LR)

        #     snapshot_tag = f"CASE{Case}_{file_name.replace('-DATA.h5', '')}"

        #     plots_dir = os.path.join(base_dir)

        #     plt.figure(figsize=(9, 4), constrained_layout=True)
        #     plt.contourf(X, Y, u_up, levels=50, cmap="coolwarm")
        #     plt.title(r"$\mathrm{u}_{\mathrm{UP}}$")
        #     plt.xlabel(r"$x$")
        #     plt.ylabel(r"$y$")
        #     cbar = plt.colorbar()
        #     cbar.set_label(r"$u$")
        #     plt.savefig(os.path.join(plots_dir, f"u_Upsampling.png"), dpi=200, bbox_inches="tight")
        #     plt.close()





    
        ######################################################
        ##      iii) Construct X_features & Y_features      ##
        ######################################################
    
        # PIV RESOLUTION
        X_features = torch.stack([
            torch.tensor(u_PIV_input),
            torch.tensor(v_PIV_input),
            torch.tensor(w_PIV_input)
        ], dim=0)

        Y_features = torch.stack([
            torch.tensor(u_data),
            torch.tensor(v_data),
            torch.tensor(w_data)
        ], dim=0)

        print(f"CASE PIV DATA SHAPES")
        print('X_features Shape:',X_features.shape)
        print('Y_features Shape:',Y_features.shape)

        out_file = os.path.join(samples_dir, f"data_preprocessing_PIV_CASEINTER_data_{file_name}")
        with h5py.File(out_file, "w") as f:
            f.create_dataset("X_features", data=X_features.numpy())
            f.create_dataset("Y_features", data=Y_features.numpy())
            f.create_dataset("mask_up", data=mask_up.astype(np.float32))
        print(f"Generado: {out_file}")




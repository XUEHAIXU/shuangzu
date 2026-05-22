# Copyright (c) 2018-2022, NVIDIA Corporation
# All rights reserved.

from isaacgym import torch_utils
from isaacgym import gymtorch
from isaacgym import gymapi

from isaacgymenvs.tasks.base.vec_task import VecTask

import numpy as np
import torch
import os


class Env(VecTask):
    def __init__(self,
                 cfg: dict,
                 rl_device: str,
                 sim_device: str,
                 graphics_device_id: int,
                 headless: bool,
                 virtual_screen_capture: bool,
                 force_render: bool,
                 ):
        """
        raw_obs:
            base orn (3), joint pos, joint vel, prev action, central phase (4), command (3)
        state:
            linear vel (3), angular vel (3), com height (1), foot contact (2), stage (5)
        """
        self.cfg = cfg
        self.expected_dofs = len(self.cfg["env"]["default_joint_positions"])
        self.raw_obs_dim = 3 + self.expected_dofs * 3 + 4 + 3
        self.history_len = self.cfg["env"]["history_len"]
        self.cfg["env"]["numObservations"] = self.raw_obs_dim * self.history_len
        self.cfg["env"]["numStates"] = 3 + 3 + 1 + 2 + 5
        self.sim_dt = self.cfg["sim"]["sim_dt"]
        self.control_dt = self.cfg["sim"]["con_dt"]
        self.cfg["env"]["controlFrequencyInv"] = int(self.control_dt / self.sim_dt + 0.5)
        self.cfg["sim"]["dt"] = self.sim_dt
        self.cfg["physics_engine"] = self.cfg["sim"]["physics_engine"]
        self.cfg["env"]["enableCameraSensors"] = self.cfg["env"]["enable_camera_sensors"]
        self.cfg["env"]["numEnvs"] = self.cfg["env"]["num_envs"]
        self.cfg["env"]["numActions"] = self.expected_dofs

        super().__init__(config=self.cfg, rl_device=rl_device, sim_device=sim_device,
                         graphics_device_id=graphics_device_id, headless=headless,
                         virtual_screen_capture=virtual_screen_capture, force_render=force_render)

        self.max_episode_length_s = self.cfg["env"]["learn"]["episode_length_s"]
        self.max_episode_length = int(self.max_episode_length_s / self.control_dt + 0.5)
        self.reward_names = self.cfg["env"]["reward_names"]
        self.cost_names = self.cfg["env"]["cost_names"]
        self.stage_names = self.cfg["env"]["stage_names"]
        self.num_rewards = len(self.reward_names)
        self.num_costs = len(self.cost_names)
        self.num_stages = len(self.stage_names)
        self.action_smooth_weight = self.cfg["env"]["control"]["action_smooth_weight"]
        self.action_scale = self.cfg["env"]["control"]["action_scale"]
        self.gait_freq = torch_utils.to_torch(
            self.cfg["env"]["learn"]["gait_frequency"],
            dtype=torch.float32, device=self.device, requires_grad=False)

        self.stand_height = self.cfg["env"]["learn"]["stand_height"]
        self.sit_height = self.cfg["env"]["learn"]["sit_height"]
        self.max_jump_height = self.cfg["env"]["learn"]["max_jump_height"]
        self.air_height = self.cfg["env"]["learn"]["air_height"]
        self.landing_vel_weights = torch_utils.to_torch(
            self.cfg["env"]["learn"]["landing_vel_weights"],
            dtype=torch.float32, device=self.device, requires_grad=False)
        self.pitch_vel_weights = torch_utils.to_torch(
            self.cfg["env"]["learn"]["pitch_vel_weights"],
            dtype=torch.float32, device=self.device, requires_grad=False)
        self.pitch_vel_caps = torch_utils.to_torch(
            self.cfg["env"]["learn"]["pitch_vel_caps"],
            dtype=torch.float32, device=self.device, requires_grad=False)
        self.pitch_vel_cap_weights = torch_utils.to_torch(
            self.cfg["env"]["learn"]["pitch_vel_cap_weights"],
            dtype=torch.float32, device=self.device, requires_grad=False)
        self.target_pitch_angle = float(self.cfg["env"]["learn"]["target_pitch_angle"])
        self.air_rot_weight = float(self.cfg["env"]["learn"]["air_rot_weight"])
        self.land_recover_weight = float(self.cfg["env"]["learn"]["land_recover_weight"])
        self.land_pitch_lock_weight = float(self.cfg["env"]["learn"]["land_pitch_lock_weight"])
        self.land_duration_s = float(self.cfg["env"]["learn"]["land_duration_s"])

        self.rew_buf = torch.zeros((self.num_envs, self.num_rewards),
                                   dtype=torch.float32, device=self.device)
        self.cost_buf = torch.zeros((self.num_envs, self.num_costs),
                                    dtype=torch.float32, device=self.device)
        self.stage_buf = torch.zeros((self.num_envs, self.num_stages),
                                     dtype=torch.float32, device=self.device)
        self.fail_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.is_half_turn_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.is_one_turn_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.cum_pitch_buf = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.start_time_buf = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.cmd_time_buf = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.land_time_buf = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        raw_actor_root_state_tensor = self.gym.acquire_actor_root_state_tensor(self.sim)
        raw_dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        raw_dof_force_tensor = self.gym.acquire_dof_force_tensor(self.sim)
        raw_net_contact_force_tensor = self.gym.acquire_net_contact_force_tensor(self.sim)
        raw_rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.root_states = gymtorch.wrap_tensor(raw_actor_root_state_tensor).view(self.num_envs, 13)
        self.dof_states = gymtorch.wrap_tensor(raw_dof_state_tensor).view(self.num_envs, self.num_dofs, 2)
        self.dof_torques = gymtorch.wrap_tensor(raw_dof_force_tensor).view(self.num_envs, self.num_dofs)
        self.contact_forces = gymtorch.wrap_tensor(raw_net_contact_force_tensor).view(self.num_envs, self.num_bodies, 3)
        self.rigid_body_states = gymtorch.wrap_tensor(raw_rigid_body_state_tensor).view(self.num_envs, self.num_bodies, 13)
        self.base_positions = self.root_states[:, :3]
        self.base_quaternions = self.root_states[:, 3:7]
        self.base_lin_vels = self.root_states[:, 7:10]
        self.base_ang_vels = self.root_states[:, 10:13]
        self.dof_positions = self.dof_states[..., 0]
        self.dof_velocities = self.dof_states[..., 1]

        if self.viewer is not None:
            p = self.base_positions[0]
            cam_pos = gymapi.Vec3(p[0] + 2.0, p[1] + 3.0, p[2] + 1.5)
            cam_target = gymapi.Vec3(*p)
            self.gym.viewer_camera_look_at(self.viewer, self.env_handles[0], cam_pos, cam_target)

        base_init_state = []
        base_init_state += self.cfg["env"]["init_base_pose"]["pos"]
        base_init_state += self.cfg["env"]["init_base_pose"]["quat"]
        base_init_state += self.cfg["env"]["init_base_pose"]["lin_vel"]
        base_init_state += self.cfg["env"]["init_base_pose"]["ang_vel"]
        self.base_init_state = torch_utils.to_torch(
            base_init_state, dtype=torch.float32, device=self.device, requires_grad=False)

        self.named_default_joint_positions = self.cfg["env"]["default_joint_positions"]
        self.named_sit_joint_positions = self.cfg["env"]["sit_joint_positions"]
        missing_default = sorted(set(self.dof_names) - set(self.named_default_joint_positions))
        missing_sit = sorted(set(self.dof_names) - set(self.named_sit_joint_positions))
        if missing_default or missing_sit:
            raise ValueError(
                f"A1LegsBackflip joint config is incomplete. "
                f"missing default={missing_default}, missing sit={missing_sit}, dofs={self.dof_names}")

        self.default_dof_positions = torch.zeros_like(
            self.dof_positions, dtype=torch.float32, device=self.device, requires_grad=False)
        self.sit_dof_positions = torch.zeros_like(
            self.dof_positions, dtype=torch.float32, device=self.device, requires_grad=False)
        for i, name in enumerate(self.dof_names):
            self.default_dof_positions[:, i] = self.named_default_joint_positions[name]
            self.sit_dof_positions[:, i] = self.named_sit_joint_positions[name]

        self.world_x = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device, requires_grad=False)
        self.world_y = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device, requires_grad=False)
        self.world_z = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device, requires_grad=False)
        self.robot_up = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device, requires_grad=False)
        self.world_x[:, 0] = 1.0
        self.world_y[:, 1] = 1.0
        self.world_z[:, 2] = 1.0
        self.robot_up[:, 2] = self.cfg["env"]["learn"]["jump_height_offset"]

        self.joint_targets = torch.zeros(
            (self.num_envs, self.num_dofs), dtype=torch.float32, device=self.device, requires_grad=False)
        self.prev_actions = torch.zeros(
            (self.num_envs, self.num_dofs), dtype=torch.float32, device=self.device, requires_grad=False)

        self.dof_pos_lower_limits = torch_utils.to_torch(
            self.cfg["env"]["learn"]["joint_pos_limit"]["lower"],
            dtype=torch.float32, device=self.device, requires_grad=False)
        self.dof_pos_lower_limits = torch.maximum(self.dof_pos_lower_limits, self.default_dof_pos_lower_limits)
        self.dof_pos_upper_limits = torch_utils.to_torch(
            self.cfg["env"]["learn"]["joint_pos_limit"]["upper"],
            dtype=torch.float32, device=self.device, requires_grad=False)
        self.dof_pos_upper_limits = torch.minimum(self.dof_pos_upper_limits, self.default_dof_pos_upper_limits)
        self.dof_vel_upper_limits = torch_utils.to_torch(
            self.cfg["env"]["learn"]["joint_vel_upper"],
            dtype=torch.float32, device=self.device, requires_grad=False)
        self.dof_vel_upper_limits = torch.minimum(self.dof_vel_upper_limits, self.default_dof_vel_upper_limits)
        self.dof_torques_upper_limits = torch_utils.to_torch(
            self.cfg["env"]["learn"]["joint_torque_upper"],
            dtype=torch.float32, device=self.device, requires_grad=False)
        self.dof_torques_upper_limits = torch.minimum(self.dof_torques_upper_limits, self.default_dof_torques_upper_limits)

        self.air_style_indices = self._joint_indices(self.cfg["env"]["learn"]["air_style_joints"])
        self.joint_sym_mat = self._build_joint_symmetry_matrix()
        self.joint_sym_constraint_mask = self._build_sym_constraint_mask()
        self.obs_sym_mat = self._build_obs_symmetry_matrix()
        self.state_sym_mat = self._build_state_symmetry_matrix()

    def _joint_indices(self, joint_names):
        index_by_name = {name: i for i, name in enumerate(self.dof_names)}
        missing = [name for name in joint_names if name not in index_by_name]
        if missing:
            raise ValueError(f"Unknown joint name(s): {missing}. Available dofs: {self.dof_names}")
        return torch_utils.to_torch(
            [index_by_name[name] for name in joint_names],
            dtype=torch.long, device=self.device, requires_grad=False)

    def _body_indices(self, body_names):
        indices = torch.zeros(len(body_names), dtype=torch.long, device=self.device, requires_grad=False)
        missing = []
        for i, name in enumerate(body_names):
            handle = self.gym.find_actor_rigid_body_handle(self.env_handles[0], self.robot_handles[0], name)
            if handle < 0:
                missing.append(name)
            indices[i] = handle
        if missing:
            raise ValueError(f"Unknown body name(s): {missing}. Available links: {self.link_names}")
        return indices

    def _build_joint_symmetry_matrix(self):
        sym = torch.zeros((self.num_dofs, self.num_dofs), device=self.device,
                          dtype=torch.float32, requires_grad=False)
        right_joints = self.cfg["env"]["symmetry"]["right_joints"]
        left_joints = self.cfg["env"]["symmetry"]["left_joints"]
        mirror_signs = self.cfg["env"]["symmetry"]["mirror_signs"]
        if not (len(right_joints) == len(left_joints) == len(mirror_signs)):
            raise ValueError("right_joints, left_joints and mirror_signs must have the same length.")
        index_by_name = {name: i for i, name in enumerate(self.dof_names)}
        for right_name, left_name, sign in zip(right_joints, left_joints, mirror_signs):
            if right_name not in index_by_name or left_name not in index_by_name:
                raise ValueError(f"Symmetry joint not found: {right_name}, {left_name}. Dofs: {self.dof_names}")
            r_idx = index_by_name[right_name]
            l_idx = index_by_name[left_name]
            sym[r_idx, l_idx] = float(sign)
            sym[l_idx, r_idx] = float(sign)
        return sym

    def _build_sym_constraint_mask(self):
        joint_names = self.cfg["env"]["symmetry"].get("sym_constraint_joints", None)
        if joint_names is None:
            return torch.ones(self.num_dofs, dtype=torch.bool, device=self.device)
        index_by_name = {name: i for i, name in enumerate(self.dof_names)}
        mask = torch.zeros(self.num_dofs, dtype=torch.bool, device=self.device)
        for name in joint_names:
            if name not in index_by_name:
                raise ValueError(f"sym_constraint_joints entry not in DOFs: {name}")
            mask[index_by_name[name]] = True
        return mask

    def _build_obs_symmetry_matrix(self):
        obs_sym = torch.zeros((self.num_obs, self.num_obs), device=self.device,
                              dtype=torch.float32, requires_grad=False)
        raw_sym = torch.eye(self.raw_obs_dim, device=self.device, dtype=torch.float32, requires_grad=False)
        raw_sym[1, 1] = -1.0
        for i in range(3):
            start = 3 + self.num_dofs * i
            raw_sym[start:start + self.num_dofs, start:start + self.num_dofs] = self.joint_sym_mat.clone()
        phase_start = 3 + 3 * self.num_dofs
        raw_sym[phase_start:phase_start + 4, phase_start:phase_start + 4] = 0.0
        raw_sym[phase_start:phase_start + 2, phase_start + 2:phase_start + 4] = torch.eye(
            2, device=self.device, dtype=torch.float32)
        raw_sym[phase_start + 2:phase_start + 4, phase_start:phase_start + 2] = torch.eye(
            2, device=self.device, dtype=torch.float32)
        command_start = phase_start + 4
        raw_sym[command_start:, command_start:] = torch.eye(
            3, device=self.device, dtype=torch.float32)
        for i in range(self.history_len):
            start = self.raw_obs_dim * i
            obs_sym[start:start + self.raw_obs_dim, start:start + self.raw_obs_dim] = raw_sym.clone()
        return obs_sym

    def _build_state_symmetry_matrix(self):
        state_sym = torch.eye(self.num_states - self.num_stages, device=self.device,
                              dtype=torch.float32, requires_grad=False)
        state_sym[1, 1] = -1.0
        state_sym[3, 3] = -1.0
        state_sym[5, 5] = -1.0
        state_sym[7:9, 7:9] = 0.0
        state_sym[7, 8] = 1.0
        state_sym[8, 7] = 1.0
        return state_sym

    def create_sim(self):
        self.sim = super().create_sim(
            self.device_id, self.graphics_device_id, self.physics_engine, self.sim_params)

        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg["env"]["terrain"]["static_friction"]
        plane_params.dynamic_friction = self.cfg["env"]["terrain"]["dynamic_friction"]
        plane_params.restitution = self.cfg["env"]["terrain"]["restitution"]
        self.gym.add_ground(self.sim, plane_params)

        asset_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/assets"
        asset_file = self.cfg["env"]["urdf_asset"]["file"]
        asset_path = os.path.join(asset_root, asset_file)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.disable_gravity = False
        asset_options.collapse_fixed_joints = True
        asset_options.fix_base_link = self.cfg["env"]["urdf_asset"]["fix_base_link"]
        asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        asset_options.replace_cylinder_with_capsule = True
        asset_options.flip_visual_attachments = self.cfg["env"]["urdf_asset"]["flip_visual_attachments"]
        asset_options.density = 0.001
        asset_options.angular_damping = 0.0
        asset_options.linear_damping = 0.0
        asset_options.max_angular_velocity = 1000.0
        asset_options.max_linear_velocity = 1000.0
        asset_options.armature = self.cfg["env"]["urdf_asset"]["armature"]
        asset_options.thickness = 0.01

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dofs = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        self.link_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        if self.num_dofs != self.expected_dofs:
            raise ValueError(
                f"URDF dof count mismatch: expected {self.expected_dofs}, got {self.num_dofs}. "
                f"Dofs: {self.dof_names}")

        rigid_shape_prop = self.gym.get_asset_rigid_shape_properties(robot_asset)
        for s in range(len(rigid_shape_prop)):
            rigid_shape_prop[s].friction = self.cfg["env"]["terrain"]["shape_friction"]
            rigid_shape_prop[s].restitution = self.cfg["env"]["terrain"]["shape_restitution"]
        self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_prop)

        dof_props = self.gym.get_asset_dof_properties(robot_asset)
        stiffness_cfg = self.cfg["env"]["control"]["stiffness"]
        damping_cfg = self.cfg["env"]["control"]["damping"]
        for i, joint_name in enumerate(self.dof_names):
            dof_props["driveMode"][i] = gymapi.DOF_MODE_POS
            dof_props["stiffness"][i] = stiffness_cfg[joint_name]
            dof_props["damping"][i] = damping_cfg[joint_name]
        self.default_dof_pos_lower_limits = torch_utils.to_torch(
            dof_props["lower"], dtype=torch.float32, device=self.device, requires_grad=False)
        self.default_dof_pos_upper_limits = torch_utils.to_torch(
            dof_props["upper"], dtype=torch.float32, device=self.device, requires_grad=False)
        self.default_dof_vel_upper_limits = torch_utils.to_torch(
            dof_props["velocity"], dtype=torch.float32, device=self.device, requires_grad=False)
        self.default_dof_torques_upper_limits = torch_utils.to_torch(
            dof_props["effort"], dtype=torch.float32, device=self.device, requires_grad=False)

        spacing = self.cfg["env"]["env_spacing"]
        env_lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        env_upper = gymapi.Vec3(spacing, spacing, spacing)
        num_envs_per_row = int(np.sqrt(self.num_envs))
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(0.0, 0.0, 0.0)
        start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
        self.robot_handles = []
        self.env_handles = []
        for i in range(self.num_envs):
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, num_envs_per_row)
            robot_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, "robot", i, 0, 0)
            self.gym.set_actor_dof_properties(env_handle, robot_handle, dof_props)
            self.gym.enable_actor_dof_force_sensors(env_handle, robot_handle)
            self.robot_handles.append(robot_handle)
            self.env_handles.append(env_handle)

        body_cfg = self.cfg["env"]["body_names"]
        self.foot_indices = self._body_indices(body_cfg["feet"])
        self.terminate_touch_indices = self._body_indices(body_cfg["terminate_touch"])
        self.undesired_touch_indices = self._body_indices(body_cfg["undesired_touch"])
        self.base_index = self._body_indices([body_cfg["base"]])[0]

    def reset(self, is_uniform_rollout=True):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        if is_uniform_rollout:
            self.progress_buf[:] = torch.randint_like(self.progress_buf, low=0, high=self.max_episode_length)
        return super().reset()

    def reset_idx(self, env_ids):
        env_ids_int32 = env_ids.to(dtype=torch.int32)

        positions_offset = torch_utils.torch_rand_float(0.95, 1.05, (len(env_ids), self.num_dofs), device=self.device)
        velocities = torch_utils.torch_rand_float(-0.05, 0.05, (len(env_ids), self.num_dofs), device=self.device)
        self.dof_positions[env_ids] = self.default_dof_positions[env_ids] * positions_offset
        self.dof_velocities[env_ids] = velocities
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_states),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

        self.root_states[env_ids] = self.base_init_state
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.progress_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.fail_buf[env_ids] = 0
        self.stage_buf[env_ids] = 0.0
        self.stage_buf[env_ids, 0] = 1.0
        self.is_half_turn_buf[env_ids] = 0
        self.is_one_turn_buf[env_ids] = 0
        self.cum_pitch_buf[env_ids] = 0.0
        self.start_time_buf[env_ids] = torch_utils.torch_rand_float(0.0, 5.0, (len(env_ids), 1), device=self.device).squeeze()
        self.cmd_time_buf[env_ids] = 0.0
        self.land_time_buf[env_ids] = 0.0

        self.prev_actions[env_ids] = 0.0
        self.joint_targets[env_ids] = self.dof_positions[env_ids]

        commands = torch.zeros((len(env_ids), 3), dtype=torch.float32, device=self.device)
        masks0 = (self.cmd_time_buf[env_ids] == 0).type(torch.float32)
        masks1 = (1.0 - masks0) * (
            self.progress_buf[env_ids] * self.control_dt < self.cmd_time_buf[env_ids] + 0.2).type(torch.float32)
        masks2 = (1.0 - masks0) * (1.0 - masks1)
        commands[:, 0] = masks0
        commands[:, 1] = masks1
        commands[:, 2] = masks2

        obs = jit_compute_observations(
            self.base_quaternions[env_ids], self.world_z[env_ids],
            self.dof_positions[env_ids], self.dof_velocities[env_ids],
            self.prev_actions[env_ids], self.progress_buf[env_ids] * self.control_dt,
            self.gait_freq, commands)
        for history_idx in range(self.history_len):
            self.obs_buf[env_ids, history_idx * self.raw_obs_dim:(history_idx + 1) * self.raw_obs_dim] = obs

        contact_forces = self.contact_forces[env_ids]
        foot_contact_forces = contact_forces[:, self.foot_indices, :]
        self.states_buf[env_ids] = jit_compute_states(
            self.base_quaternions[env_ids], self.base_lin_vels[env_ids],
            self.base_ang_vels[env_ids], self.base_positions[env_ids],
            foot_contact_forces, self.stage_buf[env_ids])

    def pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions[:] = actions
        self.joint_targets[:] = self.action_smooth_weight * (actions * self.action_scale + self.default_dof_positions) \
            + (1.0 - self.action_smooth_weight) * self.joint_targets
        self.gym.set_dof_position_target_tensor(self.sim, gymtorch.unwrap_tensor(self.joint_targets))

    def post_physics_step(self):
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_dof_force_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.progress_buf += 1

        jump_pos = self.base_positions + torch_utils.quat_rotate(self.base_quaternions, self.robot_up)
        jump_height = jump_pos[:, 2]
        com_height = self.base_positions[:, 2]

        body_z = torch_utils.quat_rotate_inverse(self.base_quaternions, self.world_z)
        base_lin_vels = torch_utils.quat_rotate_inverse(self.base_quaternions, self.base_lin_vels)
        base_ang_vels = torch_utils.quat_rotate_inverse(self.base_quaternions, self.base_ang_vels)

        in_air = self.stage_buf[:, 2] + self.stage_buf[:, 3]
        self.cum_pitch_buf += in_air * (-base_ang_vels[:, 1]) * self.control_dt

        rot_factor = torch.clamp(self.cum_pitch_buf / self.target_pitch_angle, 0.0, 1.0)
        self.rew_buf[:, 0] = self.stage_buf[:, 0] * (-torch.abs(com_height - self.stand_height))
        self.rew_buf[:, 0] += self.stage_buf[:, 1] * (-torch.abs(com_height - self.sit_height))
        self.rew_buf[:, 0] += self.stage_buf[:, 2] * (jump_height <= self.max_jump_height) * jump_height * rot_factor
        self.rew_buf[:, 0] += self.stage_buf[:, 3] * (jump_height <= self.max_jump_height) * jump_height * rot_factor
        self.rew_buf[:, 0] += self.stage_buf[:, 4] * (-torch.abs(com_height - self.stand_height))

        self.rew_buf[:, 1] = self.stage_buf[:, 0] * (-torch.arccos(torch.clamp(body_z[:, 2], -1.0, 1.0)))
        self.rew_buf[:, 1] += self.stage_buf[:, 1] * (-torch.arccos(torch.clamp(body_z[:, 2], -1.0, 1.0)))
        self.rew_buf[:, 1] += self.stage_buf[:, 2] * (
            -torch.abs(torch.arccos(torch.clamp(body_z[:, 1], -1.0, 1.0)) - np.pi / 2.0))
        self.rew_buf[:, 1] += self.stage_buf[:, 3] * (
            -torch.abs(torch.arccos(torch.clamp(body_z[:, 1], -1.0, 1.0)) - np.pi / 2.0))
        self.rew_buf[:, 1] += self.stage_buf[:, 4] * self.land_recover_weight * (
            -torch.arccos(torch.clamp(body_z[:, 2], -1.0, 1.0)))
        self.rew_buf[:, 1] += self.stage_buf[:, 4] * self.land_pitch_lock_weight * (
            -torch.abs(self.cum_pitch_buf - self.target_pitch_angle))

        vel_penalty = torch.square(base_lin_vels[:, 0]) + torch.square(base_lin_vels[:, 1]) \
            + torch.square(base_ang_vels[:, 2])
        landing_vel_penalty = self.landing_vel_weights[0] * torch.square(base_lin_vels[:, 0]) \
            + self.landing_vel_weights[1] * torch.square(base_lin_vels[:, 1]) \
            + self.landing_vel_weights[2] * torch.square(base_ang_vels[:, 2])
        self.rew_buf[:, 2] = self.stage_buf[:, 0] * (-vel_penalty)
        self.rew_buf[:, 2] += self.stage_buf[:, 1] * (-vel_penalty)
        rot_progress = 2.0 - 2.0 * torch.abs(self.cum_pitch_buf - self.target_pitch_angle) / self.target_pitch_angle
        self.rew_buf[:, 2] += self.stage_buf[:, 2] * self.air_rot_weight * rot_progress
        self.rew_buf[:, 2] += self.stage_buf[:, 3] * self.air_rot_weight * rot_progress
        pitch_vel = torch.clamp(-base_ang_vels[:, 1], 0.0, self.pitch_vel_caps[0])
        need_more = (self.cum_pitch_buf < self.target_pitch_angle).type(torch.float32)
        pitch_vel_rew = pitch_vel * need_more
        self.rew_buf[:, 2] += self.stage_buf[:, 2] * self.pitch_vel_weights[0] * pitch_vel_rew
        self.rew_buf[:, 2] += self.stage_buf[:, 3] * self.pitch_vel_weights[1] * pitch_vel_rew
        self.rew_buf[:, 2] += self.stage_buf[:, 4] * (-landing_vel_penalty)

        self.rew_buf[:, 3] = -torch.square(self.dof_torques).mean(dim=-1)

        all_style = torch.square(self.dof_positions - self.default_dof_positions).mean(dim=-1)
        sit_style = torch.square(self.dof_positions - self.sit_dof_positions).mean(dim=-1)
        air_style = torch.square(
            self.dof_positions[:, self.air_style_indices] - self.default_dof_positions[:, self.air_style_indices]
        ).mean(dim=-1)
        self.rew_buf[:, 4] = self.stage_buf[:, 0] * (-all_style)
        self.rew_buf[:, 4] += self.stage_buf[:, 1] * (-sit_style)
        self.rew_buf[:, 4] += self.stage_buf[:, 2] * (-air_style)
        self.rew_buf[:, 4] += self.stage_buf[:, 3] * (-air_style)
        self.rew_buf[:, 4] += self.stage_buf[:, 4] * (-all_style)

        foot_contact_threshold = 0.25
        foot_contact_forces = self.contact_forces[:, self.foot_indices, :]
        foot_contact = (torch.norm(foot_contact_forces, dim=2) > 1.0).type(torch.float)
        self.cost_buf[:, 0] = self.stage_buf[:, 0] * foot_contact_threshold
        self.cost_buf[:, 0] += self.stage_buf[:, 1] * foot_contact_threshold
        self.cost_buf[:, 0] += self.stage_buf[:, 2] * foot_contact_threshold
        self.cost_buf[:, 0] += self.stage_buf[:, 3] * foot_contact_threshold
        self.cost_buf[:, 0] += self.stage_buf[:, 4] * foot_contact_threshold

        term_contact = torch.any(torch.norm(self.contact_forces[:, self.terminate_touch_indices, :], dim=-1) > 1.0, dim=-1)
        undesired_contact = torch.any(torch.norm(self.contact_forces[:, self.undesired_touch_indices, :], dim=-1) > 1.0, dim=-1)
        self.cost_buf[:, 1] = self.stage_buf[:, 0] * torch.logical_or(term_contact, undesired_contact).type(torch.float)
        self.cost_buf[:, 1] += self.stage_buf[:, 1] * torch.logical_or(term_contact, undesired_contact).type(torch.float)
        self.cost_buf[:, 1] += self.stage_buf[:, 2] * torch.logical_or(term_contact, undesired_contact).type(torch.float)
        self.cost_buf[:, 1] += self.stage_buf[:, 3] * undesired_contact.type(torch.float)
        self.cost_buf[:, 1] += self.stage_buf[:, 4] * undesired_contact.type(torch.float)

        self.cost_buf[:, 2] = torch.mean((
            (self.dof_positions < self.dof_pos_lower_limits) | (self.dof_positions > self.dof_pos_upper_limits)
        ).to(torch.float), dim=-1)
        self.cost_buf[:, 3] = torch.mean(
            (torch.abs(self.dof_velocities) > self.dof_vel_upper_limits).to(torch.float), dim=-1)
        self.cost_buf[:, 4] = torch.mean(
            (torch.abs(self.dof_torques) > self.dof_torques_upper_limits).to(torch.float), dim=-1)
        self.cost_buf[:, 5] = torch.relu(-self.cum_pitch_buf)
        self.cost_buf[:, 6] = torch.relu(self.cum_pitch_buf - self.target_pitch_angle)

        from4_to0 = torch.logical_and(
            self.stage_buf[:, 4] == 1.0,
            self.progress_buf * self.control_dt > self.land_time_buf + self.land_duration_s).type(torch.float32)
        self.stage_buf[:, 4] = (1.0 - from4_to0) * self.stage_buf[:, 4]
        self.stage_buf[:, 0] = from4_to0 + (1.0 - from4_to0) * self.stage_buf[:, 0]

        from3_to4 = torch.logical_and(
            self.stage_buf[:, 3] == 1.0,
            torch.logical_and(foot_contact.mean(dim=-1) > 0.0, self.is_half_turn_buf > 0)
        ).type(torch.float32)
        self.stage_buf[:, 3] = (1.0 - from3_to4) * self.stage_buf[:, 3]
        self.stage_buf[:, 4] = from3_to4 + (1.0 - from3_to4) * self.stage_buf[:, 4]

        from2_to3 = torch.logical_and(
            self.stage_buf[:, 2] == 1.0,
            torch.logical_and(foot_contact.mean(dim=-1) < 0.1, com_height >= self.air_height)
        ).type(torch.float32)
        self.stage_buf[:, 2] = (1.0 - from2_to3) * self.stage_buf[:, 2]
        self.stage_buf[:, 3] = from2_to3 + (1.0 - from2_to3) * self.stage_buf[:, 3]

        from1_to2 = torch.logical_and(
            self.stage_buf[:, 1] == 1.0,
            torch.logical_and(com_height <= self.sit_height, foot_contact.mean(dim=-1) >= 0.9)
        ).type(torch.float32)
        self.stage_buf[:, 1] = (1.0 - from1_to2) * self.stage_buf[:, 1]
        self.stage_buf[:, 2] = from1_to2 + (1.0 - from1_to2) * self.stage_buf[:, 2]

        from0_to1 = torch.logical_and(
            self.stage_buf[:, 0] == 1.0,
            torch.logical_and(
                self.progress_buf * self.control_dt > self.start_time_buf,
                torch.logical_and(
                    com_height >= self.stand_height * 0.8,
                    torch.logical_and(
                        self.is_half_turn_buf == 0,
                        torch.logical_and(foot_contact.mean(dim=-1) >= 0.9, body_z[:, 2] > 0.95))))
        ).type(torch.float32)
        self.stage_buf[:, 0] = (1.0 - from0_to1) * self.stage_buf[:, 0]
        self.stage_buf[:, 1] = from0_to1 + (1.0 - from0_to1) * self.stage_buf[:, 1]

        self.is_half_turn_buf[:] = torch.logical_or(
            self.is_half_turn_buf > 0,
            torch.logical_and(
                base_ang_vels[:, 1] < 0,
                torch.logical_and(body_z[:, 2] < 0, body_z[:, 0] < 0))).type(torch.long)
        self.is_one_turn_buf[:] = torch.logical_or(
            self.is_one_turn_buf > 0,
            torch.logical_and(
                self.is_half_turn_buf > 0,
                torch.logical_and(body_z[:, 0] >= 0, body_z[:, 2] >= 0))).type(torch.long)
        land_masks = torch.logical_and(self.land_time_buf == 0, self.stage_buf[:, 4] == 1).type(torch.float32)
        self.land_time_buf[:] = land_masks * (self.progress_buf * self.control_dt) \
            + (1.0 - land_masks) * self.land_time_buf
        cmd_masks = torch.logical_and(self.cmd_time_buf == 0, self.stage_buf[:, 1] == 1).type(torch.float32)
        self.cmd_time_buf[:] = cmd_masks * (self.progress_buf * self.control_dt) \
            + (1.0 - cmd_masks) * self.cmd_time_buf

        body_contacts = torch.any(torch.norm(self.contact_forces[:, self.terminate_touch_indices, :], dim=-1) > 1.0, dim=-1)
        landing_wo_turns = torch.logical_and(
            self.stage_buf[:, 3] == 1.0,
            torch.logical_and(foot_contact.mean(dim=-1) > 0.0, self.is_half_turn_buf == 0))
        body_balances = torch.logical_and(
            self.stage_buf[:, 0] + self.stage_buf[:, 1] >= 1.0,
            body_z[:, 2] < 0.5)
        self.cost_buf[:, 1] += landing_wo_turns.type(torch.float)
        self.fail_buf[:] = torch.logical_or(body_contacts, body_balances).type(torch.long)

        self.reset_buf[:] = torch.where(
            self.progress_buf >= self.max_episode_length,
            torch.ones_like(self.reset_buf), self.fail_buf)

        commands = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        masks0 = (self.cmd_time_buf == 0).type(torch.float32)
        masks1 = (1.0 - masks0) * (
            self.progress_buf * self.control_dt < self.cmd_time_buf + 0.2).type(torch.float32)
        masks2 = (1.0 - masks0) * (1.0 - masks1)
        commands[:, 0] = masks0
        commands[:, 1] = masks1
        commands[:, 2] = masks2

        obs = jit_compute_observations(
            self.base_quaternions, self.world_z,
            self.dof_positions, self.dof_velocities,
            self.prev_actions, self.progress_buf * self.control_dt, self.gait_freq, commands)
        self.obs_buf[:, :-self.raw_obs_dim] = self.obs_buf[:, self.raw_obs_dim:].clone()
        self.obs_buf[:, -self.raw_obs_dim:] = obs

        self.states_buf[:] = jit_compute_states(
            self.base_quaternions, self.base_lin_vels, self.base_ang_vels, self.base_positions,
            foot_contact_forces, self.stage_buf)

        self.extras["costs"] = self.cost_buf.clone()
        self.extras["fails"] = self.fail_buf.clone()
        self.extras["next_obs"] = self.obs_buf.clone()
        self.extras["next_states"] = self.states_buf.clone()
        self.extras["dones"] = self.reset_buf.clone()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self.reset_idx(env_ids)


@torch.jit.script
def jit_compute_states(
    base_quaternions, base_lin_vels, base_ang_vels, base_positions,
    foot_contact_forces, stages,
):
    bb_lin_vels = torch_utils.quat_rotate_inverse(base_quaternions, base_lin_vels)
    bb_ang_vels = torch_utils.quat_rotate_inverse(base_quaternions, base_ang_vels)
    com_height = base_positions[:, 2:3]
    foot_contacts = (torch.norm(foot_contact_forces, dim=2) > 1.0).type(torch.float)
    states = torch.cat([
        bb_lin_vels, bb_ang_vels, com_height, foot_contacts, stages], dim=-1)
    return states


@torch.jit.script
def jit_compute_observations(
    base_quat, world_z, dof_pos, dof_vel,
    prev_actions, world_time, gait_freq, command,
):
    obs_list = []
    obs_list.append(torch_utils.quat_rotate_inverse(base_quat, world_z))
    obs_list.append(dof_pos)
    obs_list.append(dof_vel)
    obs_list.append(prev_actions)
    obs_list.append(torch.cos(2.0 * np.pi * gait_freq * world_time.unsqueeze(dim=-1)))
    obs_list.append(torch.sin(2.0 * np.pi * gait_freq * world_time.unsqueeze(dim=-1)))
    obs_list.append(torch.cos(2.0 * np.pi * gait_freq * world_time.unsqueeze(dim=-1) + np.pi))
    obs_list.append(torch.sin(2.0 * np.pi * gait_freq * world_time.unsqueeze(dim=-1) + np.pi))
    obs_list.append(command)
    obs = torch.cat(obs_list, dim=-1)
    return obs

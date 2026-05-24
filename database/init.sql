-- MySQL 初始化脚本：包含表结构和默认业务配置。
-- 更推荐使用 `python init_db.py`，它会按当前模型自动建表并写入默认值。

CREATE DATABASE IF NOT EXISTS `vehicle_localization_db`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE `vehicle_localization_db`;

CREATE TABLE IF NOT EXISTS `users` (
  `id` INT NOT NULL AUTO_INCREMENT,
  `username` VARCHAR(50) NOT NULL,
  `password_hash` VARCHAR(255) NOT NULL,
  `role` VARCHAR(20) DEFAULT 'user',
  `created_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_users_username` (`username`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `camera_intrinsics` (
  `id` INT NOT NULL AUTO_INCREMENT,
  `name` VARCHAR(100) NOT NULL DEFAULT 'Default Camera',
  `fx` FLOAT NOT NULL,
  `fy` FLOAT NOT NULL,
  `cx` FLOAT NOT NULL,
  `cy` FLOAT NOT NULL,
  `dist_coeffs` VARCHAR(100) NULL,
  `camera_height` FLOAT DEFAULT 1.5,
  `created_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `system_config` (
  `id` INT NOT NULL AUTO_INCREMENT,
  `setting_key` VARCHAR(100) NOT NULL,
  `setting_value` VARCHAR(255) NOT NULL,
  `description` VARCHAR(255) NULL,
  `updated_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_system_config_setting_key` (`setting_key`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `vehicle_classes` (
  `id` INT NOT NULL AUTO_INCREMENT,
  `class_name` VARCHAR(50) NOT NULL,
  `physical_height` FLOAT NOT NULL,
  `description` VARCHAR(100) NULL,
  `updated_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_vehicle_classes_class_name` (`class_name`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `alert_rules` (
  `id` INT NOT NULL AUTO_INCREMENT,
  `rule_name` VARCHAR(50) NOT NULL,
  `rule_value` FLOAT NOT NULL,
  `description` VARCHAR(255) NULL,
  `is_active` BOOLEAN DEFAULT TRUE,
  `updated_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_alert_rules_rule_name` (`rule_name`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `detection_logs` (
  `id` INT NOT NULL AUTO_INCREMENT,
  `timestamp` TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  `media_path` VARCHAR(255) NULL,
  `media_type` VARCHAR(20) DEFAULT 'image',
  `result_json` TEXT NULL,
  `user_id` INT NULL,
  `camera_id` INT NULL,
  PRIMARY KEY (`id`),
  KEY `idx_detection_logs_user_id` (`user_id`),
  KEY `idx_detection_logs_camera_id` (`camera_id`),
  CONSTRAINT `fk_detection_logs_user_id`
    FOREIGN KEY (`user_id`) REFERENCES `users` (`id`)
    ON DELETE SET NULL,
  CONSTRAINT `fk_detection_logs_camera_id`
    FOREIGN KEY (`camera_id`) REFERENCES `camera_intrinsics` (`id`)
    ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO `camera_intrinsics`
  (`id`, `name`, `fx`, `fy`, `cx`, `cy`, `camera_height`)
VALUES
  (1, 'Front Camera', 750.0, 675.0, 640.0, 360.0, 1.5)
ON DUPLICATE KEY UPDATE
  `fx` = VALUES(`fx`),
  `fy` = VALUES(`fy`),
  `cx` = VALUES(`cx`),
  `cy` = VALUES(`cy`),
  `camera_height` = VALUES(`camera_height`);

INSERT INTO `system_config`
  (`setting_key`, `setting_value`, `description`)
VALUES
  ('model.conf', '0.25', 'YOLO 置信度阈值'),
  ('model.active_model', 'weights/YOLOv26best.pt', '当前启用模型权重'),
  ('system.use_yolop', 'True', '是否开启 YOLOPv2 辅助检测')
ON DUPLICATE KEY UPDATE
  `setting_value` = VALUES(`setting_value`),
  `description` = VALUES(`description`);

INSERT INTO `vehicle_classes`
  (`class_name`, `physical_height`, `description`)
VALUES
  ('car', 1.50, '小型轿车'),
  ('van', 2.20, '面包车/MPV'),
  ('truck', 3.00, '卡车/货车'),
  ('bus', 3.20, '公交/大巴'),
  ('pedestrian', 1.70, '行人'),
  ('person', 1.70, '行人'),
  ('cyclist', 1.75, '骑行者'),
  ('tram', 3.50, '有轨电车'),
  ('misc', 1.50, '默认兜底'),
  ('toy_car', 0.15, '答辩演示玩具车')
ON DUPLICATE KEY UPDATE
  `physical_height` = VALUES(`physical_height`),
  `description` = VALUES(`description`);

INSERT INTO `alert_rules`
  (`rule_name`, `rule_value`, `description`, `is_active`)
VALUES
  ('ttc_threshold', 2.5, 'TTC 碰撞预警阈值（秒）', TRUE),
  ('warn_dist', 3.0, '纵向绝对安全距离（米）', TRUE)
ON DUPLICATE KEY UPDATE
  `rule_value` = VALUES(`rule_value`),
  `description` = VALUES(`description`),
  `is_active` = VALUES(`is_active`);

-- 管理员账号不写入 SQL 文件，首次启动时由应用根据 DEFAULT_ADMIN_USERNAME /
-- DEFAULT_ADMIN_PASSWORD 自动创建，避免把真实密码或固定哈希提交到公开仓库。

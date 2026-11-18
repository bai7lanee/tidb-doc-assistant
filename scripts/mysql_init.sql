-- 为 TiDB 文档问答助手创建独立的库和账号。用 root 执行一次：
--   mysql -u root -p < scripts/mysql_init.sql
-- 账号只能从本机连接，只对 tidb_rag 库有权限。密码已同时写入 .env 的 MYSQL_URL（.env 不提交）。
CREATE DATABASE IF NOT EXISTS tidb_rag DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS 'tidb_rag'@'localhost' IDENTIFIED BY '__PASSWORD__';
GRANT ALL PRIVILEGES ON tidb_rag.* TO 'tidb_rag'@'localhost';
FLUSH PRIVILEGES;

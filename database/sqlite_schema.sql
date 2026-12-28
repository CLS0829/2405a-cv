-- 工业质检系统 SQLite 结构（工单04 导出，不含业务数据）
-- 来源库: C:\Users\caolisheng\Desktop\工单\工单02\experiments\qc_mvp.db
-- 说明: 应用启动时 src/common/db.py::init_db 会幂等建表；本文件供审阅与手动初始化。

CREATE TABLE api_call_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT,
            method TEXT,
            path TEXT,
            route_pattern TEXT,
            status_code INTEGER,
            duration_ms REAL,
            task_id TEXT,
            client_ip TEXT,
            created_at TEXT
        );

CREATE TABLE badcase_tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id TEXT UNIQUE,
            dataset_id TEXT,
            case_id TEXT,
            input_path TEXT,
            problem_category TEXT,
            problem_type TEXT,
            model_version TEXT,
            prediction_json TEXT,
            dataset_label TEXT,
            human_label TEXT,
            human_decision TEXT,
            root_cause TEXT,
            improvement TEXT,
            status TEXT DEFAULT 'pending',
            reviewer TEXT,
            review_note TEXT,
            created_at TEXT,
            updated_at TEXT,
            UNIQUE(model_version, case_id, problem_category)
        );

CREATE TABLE badcases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                badcase_id TEXT,
                dataset_id TEXT,
                case_id TEXT,
                problem_type TEXT,
                model_version TEXT,
                record_json TEXT,
                created_at TEXT,
                UNIQUE(model_version, case_id, badcase_id)
            );

CREATE TABLE datasets (
                dataset_id TEXT PRIMARY KEY,
                version TEXT,
                name TEXT,
                status TEXT,
                stats_json TEXT,
                updated_at TEXT
            );

CREATE TABLE error_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT,
            source TEXT,
            level TEXT,
            message TEXT,
            path TEXT,
            created_at TEXT
        );

CREATE TABLE evaluations (
                eval_id TEXT PRIMARY KEY,
                dataset_id TEXT,
                model_version TEXT,
                source TEXT,
                metrics_json TEXT,
                predictions_csv TEXT,
                report_path TEXT,
                created_at TEXT
            );

CREATE TABLE inference_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT,
            domain TEXT,
            model_name TEXT,
            model_version TEXT,
            latency_ms REAL,
            status TEXT,
            detail_json TEXT,
            created_at TEXT
        );

CREATE TABLE models (
                model_version TEXT PRIMARY KEY,
                dataset_id TEXT,
                model_name TEXT,
                weights TEXT,
                params_json TEXT,
                metrics_json TEXT,
                git_commit TEXT,
                created_at TEXT
            );

CREATE TABLE predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT,
                case_id TEXT,
                dataset_id TEXT,
                input_path TEXT,
                ground_truth_json TEXT,
                output_json TEXT,
                model_version TEXT,
                latency_ms REAL,
                created_at TEXT
            );

CREATE TABLE tasks (
                task_id TEXT PRIMARY KEY,
                task_type TEXT,
                dataset_id TEXT,
                model_version TEXT,
                status TEXT,
                params_json TEXT,
                result_json TEXT,
                error TEXT,
                created_at TEXT,
                updated_at TEXT
            );

CREATE INDEX idx_bct_cat ON badcase_tickets(problem_category);

CREATE INDEX idx_bct_status ON badcase_tickets(status);

CREATE INDEX idx_call_created ON api_call_logs(created_at);

CREATE INDEX idx_call_path ON api_call_logs(path);

CREATE INDEX idx_err_created ON error_logs(created_at);

CREATE INDEX idx_inf_created ON inference_logs(created_at);

CREATE INDEX idx_inf_domain ON inference_logs(domain);

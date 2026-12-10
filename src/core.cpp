#include "core.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <sqlite3.h>

namespace {

class Query {
public:
    Query(sqlite3 *db, const std::string &sql) {
        sqlite3_stmt *stmt = nullptr;
        const int status = sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr);
        stmt_.reset(stmt);
        if (status != SQLITE_OK)
            throw std::runtime_error(sqlite3_errmsg(db));
    }

    bool next() const {
        const int status = sqlite3_step(stmt_.get());
        if (status == SQLITE_ROW)
            return true;
        if (status == SQLITE_DONE)
            return false;
        throw std::runtime_error(sqlite3_errmsg(sqlite3_db_handle(stmt_.get())));
    }

    int integer(int column) const { return sqlite3_column_int(stmt_.get(), column); }
    double real(int column) const { return sqlite3_column_double(stmt_.get(), column); }
    std::string string(int column) const {
        const auto *text = sqlite3_column_text(stmt_.get(), column);
        return text ? reinterpret_cast<const char *>(text) : "";
    }

private:
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> stmt_{nullptr, sqlite3_finalize};
};

}

std::vector<Run> loadRuns(const std::filesystem::path &path) {
    sqlite3 *handle = nullptr;
    const int status = sqlite3_open_v2(path.u8string().c_str(), &handle, SQLITE_OPEN_READONLY, nullptr);
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(handle, sqlite3_close);
    if (status != SQLITE_OK)
        throw std::runtime_error(handle ? sqlite3_errmsg(handle) : "Cannot open SQLite database");

    std::string sql = "SELECT runs.run_id, split, fault_class, time_min, label";
    for (const char *name : SensorNames)
        sql += std::string(", ") + name;
    sql += " FROM samples JOIN runs USING(run_id) ORDER BY runs.run_id, time_min";
    Query query(db.get(), sql);

    std::vector<Run> runs;
    while (query.next()) {
        const int id = query.integer(0);
        if (runs.empty() || runs.back().id != id)
            runs.push_back({id, query.string(1), query.integer(2), {}});
        Sample sample{query.real(3), {}, query.integer(4)};
        if (sample.label < 0 || sample.label > KnownClasses)
            throw std::runtime_error("Invalid sample label");
        for (int i = 0; i < SensorCount; ++i) {
            sample.sensors[i] = query.real(5+i);
            if (!std::isfinite(sample.sensors[i]))
                throw std::runtime_error("Nonfinite sensor value");
        }
        runs.back().samples.push_back(sample);
    }
    if (runs.empty())
        throw std::runtime_error("Empty database");
    return runs;
}

#ifndef DESCARTES_ORBIT_BALL_MPI_HPP
#define DESCARTES_ORBIT_BALL_MPI_HPP

#include "descartes_orbit_ball/process_group.hpp"

#include <mpi.h>

#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

// The processes of section M8 over MPI. Communication uses MPI's default fatal error handler.
namespace descartes_orbit_ball
{
    // MPI for the life of the object: one per process, before any communication.
    class mpi_session
    {
    public:
        mpi_session(int& argc, char**& argv)
        {
            int provided = 0;
            if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS)
                throw std::runtime_error{"MPI_Init_thread failed"};
            if (provided < MPI_THREAD_FUNNELED)
            {
                std::fputs("MPI does not provide MPI_THREAD_FUNNELED\n", stderr);
                MPI_Abort(MPI_COMM_WORLD, 2);
                std::abort();
            }
        }

        mpi_session(const mpi_session&) = delete;
        mpi_session& operator=(const mpi_session&) = delete;

        ~mpi_session() { MPI_Finalize(); }
    };

    // A committed contiguous datatype of one Value, so that MPI counts values, not bytes.
    template<message Value>
    class mpi_datatype
    {
    private:
        MPI_Datatype handle_ = MPI_DATATYPE_NULL;

    public:
        mpi_datatype()
        {
            MPI_Type_contiguous(static_cast<int>(sizeof(Value)), MPI_BYTE, &handle_);
            MPI_Type_commit(&handle_);
        }

        mpi_datatype(const mpi_datatype&) = delete;
        mpi_datatype& operator=(const mpi_datatype&) = delete;

        ~mpi_datatype() { MPI_Type_free(&handle_); }

        [[nodiscard]] MPI_Datatype handle() const noexcept { return handle_; }
    };

    // The processes of a communicator, which this object does not own.
    class mpi_processes
    {
    private:
        MPI_Comm handle_;

    public:
        // This adapter counts and places at most this many values per gather.
        static constexpr std::size_t MAX_GATHER_VALUES = INT_MAX;

        // explicit: an MPI handle names a group of processes; it is not converted into one.
        explicit mpi_processes(MPI_Comm handle) noexcept : handle_{handle} {}

        [[nodiscard]] int rank() const
        {
            int rank = 0;
            MPI_Comm_rank(handle_, &rank);
            return rank;
        }

        [[nodiscard]] int size() const
        {
            int size = 0;
            MPI_Comm_size(handle_, &size);
            return size;
        }

        // The rank among the processes of this node, which picks the node's device.
        [[nodiscard]] int local_rank() const
        {
            MPI_Comm node = MPI_COMM_NULL;
            MPI_Comm_split_type(handle_, MPI_COMM_TYPE_SHARED, rank(), MPI_INFO_NULL, &node);
            int rank = 0;
            MPI_Comm_rank(node, &rank);
            MPI_Comm_free(&node);
            return rank;
        }

        void barrier() const { MPI_Barrier(handle_); }

        [[noreturn]] void abort(int status) const noexcept
        {
            MPI_Abort(handle_, status);
            std::abort();
        }

        // The largest of every process's value, on every process.
        [[nodiscard]] int maximum(int value) const
        {
            int largest = 0;
            MPI_Allreduce(&value, &largest, 1, MPI_INT, MPI_MAX, handle_);
            return largest;
        }

        // Every process receives the root's values (step 1 of section M8).
        template<message Value>
        void broadcast(std::span<Value> values, int root) const
        {
            const mpi_datatype<Value> type;
            MPI_Bcast(values.data(), count_of_(values.size()), type.handle(), root, handle_);
        }

        // The root receives every process's values in rank order into `all`, whose size is the
        // sum of all counts; `all` is not read on the other processes (step 28 of section M8).
        template<message Value>
        void gather(std::span<const Value> mine, std::span<Value> all, int root) const
        {
            const mpi_datatype<Value> type;
            if (mine.size() > MAX_GATHER_VALUES)
            {
                std::fputs("MPI gather send count exceeds INT_MAX\n", stderr);
                abort(2);
            }
            const int count = static_cast<int>(mine.size());
            const bool receiving = rank() == root;
            std::vector<int> counts(receiving ? static_cast<std::size_t>(size()) : 0);
            std::vector<int> displacements(counts.size());
            MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, root, handle_);
            if (receiving)
            {
                // MPI communicator sizes and counts are both int.
                if (all.size() > MAX_GATHER_VALUES
                    || std::accumulate(counts.begin(), counts.end(), 0ULL) != all.size())
                {
                    std::fputs("MPI gather counts exceed INT_MAX or do not match the receive buffer\n", stderr);
                    abort(2);
                }
            }
            std::exclusive_scan(counts.begin(), counts.end(), displacements.begin(), 0);
            MPI_Gatherv(mine.data(), count, type.handle(), all.data(), counts.data(), displacements.data(), type.handle(), root,
                handle_);
        }

    private:
        // MPI 3 counts and displacements are ints; throws std::length_error for more.
        static void require_count_(std::size_t values)
        {
            if (values > static_cast<std::size_t>(INT_MAX))
                throw std::length_error{"an MPI message of more than INT_MAX values"};
        }

        [[nodiscard]] static int count_of_(std::size_t values)
        {
            require_count_(values);
            return static_cast<int>(values);
        }
    };

    static_assert(process_group<mpi_processes>);
} // namespace descartes_orbit_ball

#endif // DESCARTES_ORBIT_BALL_MPI_HPP

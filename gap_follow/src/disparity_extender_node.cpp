#include "rclcpp/rclcpp.hpp"
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include "sensor_msgs/msg/laser_scan.hpp"
#include "ackermann_msgs/msg/ackermann_drive_stamped.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "visualization_msgs/msg/marker.hpp"

// ============================================================================
// DisparityExtender Node
// ============================================================================
// Implements the Disparity Extender algorithm for reactive autonomous driving.
//
// Core idea (from Otterness, 2019):
//   At every LiDAR scan, find the farthest point the car can safely drive
//   toward in a straight line — accounting for the car's physical width —
//   and drive there as fast as the forward distance allows.
//
// The "disparity extension" step is what distinguishes this from a naive
// "drive toward the farthest point" approach: when two adjacent LiDAR
// readings differ significantly (a "disparity"), the closer reading is
// extended outward into the apparent open space. This masks angles that
// look safe to a single-point sensor but would cause the car's body to
// clip the obstacle edge.
//
// Topics (same as reference Follow Gap node):
//   Subscribe: /scan        (sensor_msgs/LaserScan)
//   Publish:   /drive       (ackermann_msgs/AckermannDriveStamped)
//              /disparities (sensor_msgs/LaserScan)  — post-extension scan for viz
// ============================================================================

class DisparityExtender : public rclcpp::Node
{
public:
    DisparityExtender() : Node("disparity_extender_node")
    {
        // ----- Tunable parameters -----
        // car_width: physical width of the car in meters. Used to calculate
        // how many LiDAR samples to mask beside each obstacle edge.
        // Err slightly wide rather than narrow — a bigger safety margin
        // costs you a little speed but prevents clipping.
        this->declare_parameter("car_width", 0.30);

        // disparity_threshold: minimum difference (meters) between two adjacent
        // LiDAR readings to be treated as a disparity (obstacle edge).
        // 0.2–0.4 m works well; too low causes false positives from noise,
        // too high misses small obstacles.
        this->declare_parameter("disparity_threshold", 0.30);

        // max_range: cap LiDAR readings at this distance (meters).
        // Prevents extremely long open hallways from artificially dominating
        // the best-point selection.
        this->declare_parameter("max_range", 10.0);

        // Speed control: the car scales its speed linearly between
        // min_speed and max_speed based on the forward-facing clear distance.
        this->declare_parameter("max_speed", 3.0);
        this->declare_parameter("min_speed", 0.5);

        // full_speed_distance: forward clear distance (m) at which we allow max speed.
        this->declare_parameter("full_speed_distance", 3.0);

        // stop_distance: forward clear distance (m) below which we stop entirely.
        this->declare_parameter("stop_distance", 0.3);

        // safe_side_distance: if anything this close (m) appears in the rear-side
        // quarter on the side we're turning toward, we go straight instead to
        // protect the rear of the car from clipping while turning.
        this->declare_parameter("safe_side_distance", 0.3);

        // wheelbase: distance between front and rear axles (meters).
        // Used together with min_turn_radius to compute how much the front-outer
        // corner of the car sweeps beyond car_width/2 when turning.
        this->declare_parameter("wheelbase", 0.33);

        // min_turn_radius: the tightest turning radius the car can execute at
        // the rear axle center (meters). Smaller = more agile car. Tune this to
        // match your servo limits; overestimating it is the safe direction.
        this->declare_parameter("min_turn_radius", 0.5);

        // max_steering_angle: hard cap (radians) on commanded steering angle.
        // This prevents huge scan angles (up to +-90 deg) from being sent to
        // the VESC mapping, which otherwise causes frequent clipping.
        this->declare_parameter("max_steering_angle", 0.34);

        // Debugging controls
        this->declare_parameter("debug_enabled", true);
        this->declare_parameter("debug_log_every_n_scans", 10);
        this->declare_parameter("emergency_stop", false);  // ADD THIS

        // Fetch all parameters
        car_width_          = this->get_parameter("car_width").as_double();
        disp_threshold_     = this->get_parameter("disparity_threshold").as_double();
        max_range_          = this->get_parameter("max_range").as_double();
        max_speed_          = this->get_parameter("max_speed").as_double();
        min_speed_          = this->get_parameter("min_speed").as_double();
        full_speed_dist_    = this->get_parameter("full_speed_distance").as_double();
        stop_dist_          = this->get_parameter("stop_distance").as_double();
        safe_side_dist_     = this->get_parameter("safe_side_distance").as_double();
        wheelbase_          = this->get_parameter("wheelbase").as_double();
        min_turn_radius_    = this->get_parameter("min_turn_radius").as_double();
        max_steering_angle_ = this->get_parameter("max_steering_angle").as_double();
        debug_enabled_      = this->get_parameter("debug_enabled").as_bool();
        debug_every_n_scans_ = this->get_parameter("debug_log_every_n_scans").as_int();
        debug_every_n_scans_ = std::max<int64_t>(1, debug_every_n_scans_);
        emergency_stop_     = this->get_parameter("emergency_stop").as_bool();  // ADD THIS

        // How much the front-outer corner overhangs car_width/2 at max steering:
        //   outer_sweep = sqrt(R² + L²)   (distance from rear-axle pivot to front corner)
        //   turning_clearance = outer_sweep - R
        // This extra clearance is added to car_width/2 when extending disparities so
        // the masked region is wide enough for the car to safely complete the turn.
        turning_clearance_  = std::sqrt(min_turn_radius_ * min_turn_radius_ +
                                        wheelbase_       * wheelbase_)
                              - min_turn_radius_;

        // Subscriber and publisher (same topics as the reference Follow Gap node)
        lidar_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
            lidar_topic_, 10,
            std::bind(&DisparityExtender::lidar_callback, this, std::placeholders::_1));

        drive_pub_ = this->create_publisher<ackermann_msgs::msg::AckermannDriveStamped>(
            drive_topic_, 10);

        disparities_pub_ = this->create_publisher<sensor_msgs::msg::LaserScan>(
            "/disparities", 10);

        preprocessed_pub_ = this->create_publisher<sensor_msgs::msg::LaserScan>(
            "/disparities_preprocessed", 10);

        best_point_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>(
            "/best_point", 10);

        best_point_marker_pub_ = this->create_publisher<visualization_msgs::msg::Marker>(
            "/best_point_marker", 10);

        RCLCPP_INFO(this->get_logger(), "DisparityExtender node started.");
        RCLCPP_INFO(this->get_logger(),
                    "Params: car_width=%.3f, disp_thresh=%.3f, max_range=%.3f, max_steer=%.3f, debug=%s every_n=%ld",
                    car_width_, disp_threshold_, max_range_, max_steering_angle_,
                    debug_enabled_ ? "true" : "false",
                    debug_every_n_scans_);
    }

private:
    // -------------------------------------------------------------------------
    // ROS infrastructure
    // -------------------------------------------------------------------------
    const std::string lidar_topic_ = "/scan";
    const std::string drive_topic_ = "/drive";

    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr lidar_sub_;
    rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr drive_pub_;
    rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr disparities_pub_;
    rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr preprocessed_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr best_point_pub_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr best_point_marker_pub_;

    // -------------------------------------------------------------------------
    // Parameters
    // -------------------------------------------------------------------------
    double car_width_;
    double disp_threshold_;
    double max_range_;
    double max_speed_;
    double min_speed_;
    double full_speed_dist_;
    double stop_dist_;
    double safe_side_dist_;
    double wheelbase_;
    double min_turn_radius_;
    double max_steering_angle_;
    double turning_clearance_;  // computed: sqrt(R²+L²) - R
    bool debug_enabled_;
    int64_t debug_every_n_scans_;
    bool emergency_stop_;  // ADD THIS
    uint64_t scan_count_ = 0;

    struct LidarPreprocessStats {
        int num_nan = 0;
        int num_pos_inf = 0;
        int num_neg_inf = 0;
        int num_negative = 0;
        int num_capped = 0;
        int num_zeros = 0;
    };

    struct DisparityStats {
        int num_disparities = 0;
        int num_points_masked = 0;
        int max_mask_width = 0;
    };

    const double PI = 3.141592;

    // =========================================================================
    // Step 1 — Preprocess raw LiDAR data
    // =========================================================================
    // Sanitises the raw scan before any algorithm logic runs:
    //   - Replace NaN / -Inf / negative values with 0 (treat invalid as blocked)
    //   - Replace +Inf with max_range_ (open space / no return)
    //   - Cap readings at max_range_ so an infinitely long corridor doesn't
    //     dominate the best-point selection
    // Returns a clean working copy; does NOT modify the original message.
    std::vector<float> preprocess_lidar(const std::vector<float>& raw,
                                        LidarPreprocessStats* stats)
    {
        std::vector<float> ranges(raw.size());
        for (size_t i = 0; i < raw.size(); i++) {
            float r = raw[i];
            if (std::isnan(r)) {
                if (stats) stats->num_nan++;
                r = 0.0f;
            } else if (std::isinf(r)) {
                if (r > 0.0f) {
                    // IMPORTANT: +Inf usually means "no return", i.e. open space.
                    // Keep it as open by mapping to max_range_, not zero.
                    if (stats) stats->num_pos_inf++;
                    r = static_cast<float>(max_range_);
                } else {
                    if (stats) stats->num_neg_inf++;
                    r = 0.0f;
                }
            } else if (r < 0.0f) {
                if (stats) stats->num_negative++;
                r = 0.0f;  // invalid physical range
            }

            if (r > static_cast<float>(max_range_)) {
                if (stats) stats->num_capped++;
                r = static_cast<float>(max_range_);
            }
            if (r == 0.0f && stats) {
                stats->num_zeros++;
            }

            ranges[i] = r;
        }
        return ranges;
    }

    // =========================================================================
    // Step 2 — Extend disparities
    // =========================================================================
    // This is the heart of the algorithm. For each pair of adjacent readings
    // where |ranges[i+1] - ranges[i]| exceeds disp_threshold_, one side is
    // significantly closer — that's an obstacle edge.
    //
    // The problem: the LiDAR is a single point, but the car has width. Angles
    // just past the obstacle edge still show the full open distance beyond it,
    // even though the car's body would clip the obstacle when driving that way.
    //
    // The fix: calculate how many LiDAR samples equal half the car width at
    // the obstacle's distance, then overwrite those samples on the "open" side
    // of the disparity with the obstacle's closer distance. This makes those
    // angles appear blocked, so the best-point search will never target them.
    //
    // Rule: never overwrite a reading with a VALUE LARGER than what's already
    // there — that would incorrectly clear an existing obstacle.
    void extend_disparities(std::vector<float>& ranges,
                            double angle_increment,
                            DisparityStats* stats)
    {
        // IMPORTANT: detect disparities from an immutable source snapshot.
        // Writing back into `ranges` while also reading from it causes
        // cascading self-induced disparities and can collapse the scan.
        const std::vector<float> source = ranges;
        int n = static_cast<int>(ranges.size());

        for (int i = 0; i < n - 1; i++) {
            float l = source[i];
            float r = source[i + 1];

            float diff = r - l;  // positive → right side is farther (left is obstacle)
                                 // negative → left side is farther (right is obstacle)

            if (std::abs(diff) < static_cast<float>(disp_threshold_)) continue;

            if (stats) stats->num_disparities++;

            // Determine which side holds the obstacle edge (closer reading)
            float obstacle_dist  = (diff > 0) ? l : r;
            bool  left_is_closer = (diff > 0);  // left = lower index

            // Do not extend from invalid/zero-distance points. If we allow
            // obstacle_dist ~ 0 here, we rapidly paint neighboring rays to 0.
            if (obstacle_dist <= 0.01f) {
                continue;
            }

            // How many indices do we need to mask beside the obstacle edge?
            // The effective half-width has two components:
            //   1. car_width/2  — the static body clearance
            //   2. turning_clearance_ — the extra sweep of the front-outer corner
            //      when the car turns at maximum steering (sqrt(R²+L²) - R).
            //      Without this, the car clips the inside of corners even though
            //      the LiDAR point would clear them.
            // At distance D:  θ = arctan(effective_half_width / D) ≈ half_width / D
            // N = ceil(θ / angle_increment)
            int num_mask = 0;
            double effective_half_width = car_width_ / 2.0 + turning_clearance_;
            double half_width_angle = effective_half_width / obstacle_dist;
            num_mask = static_cast<int>(std::ceil(half_width_angle / angle_increment));

            if (stats) {
                stats->max_mask_width = std::max(stats->max_mask_width, num_mask);
            }

            if (left_is_closer) {
                // Obstacle edge is at index i (left/closer). The gap opens up to
                // the right (higher indices). Mask rightward from i+1.
                for (int j = i + 1; j <= i + 1 + num_mask && j < n; j++) {
                    if (ranges[j] > obstacle_dist) {
                        ranges[j] = obstacle_dist;
                        if (stats) stats->num_points_masked++;
                    }
                }
            } else {
                // Obstacle edge is at index i+1 (right/closer). The gap opens up
                // to the left (lower indices). Mask leftward from i.
                for (int j = i; j >= i - num_mask && j >= 0; j--) {
                    if (ranges[j] > obstacle_dist) {
                        ranges[j] = obstacle_dist;
                        if (stats) stats->num_points_masked++;
                    }
                }
            }
        }
    }

    int closest_index_to_zero_angle(double angle_min, double angle_increment, int n) const
    {
        int idx = static_cast<int>(std::round(-angle_min / angle_increment));
        return std::clamp(idx, 0, n - 1);
    }

    // =========================================================================
    // Step 3 — Find best (farthest safe) point in the forward hemisphere
    // =========================================================================
    // Searches the filtered ranges for the farthest reading within ±90° of
    // the car's forward axis. Driving toward this point is the greedy
    // "shortest safe path" decision that the algorithm bases its optimality on.
    //
    // Returns -1 if no valid forward point is found (should be very rare).
    int find_best_point(const std::vector<float>& ranges,
                        double angle_min,
                        double angle_increment)
    {
        int best_index = -1;
        float best_dist = -1.0f;
        int n = static_cast<int>(ranges.size());

        for (int i = 0; i < n; i++) {
            double angle = angle_min + i * angle_increment;

            // Restrict to the forward hemisphere — don't let the car chase
            // a path that's actually behind it.
            if (angle < -PI / 2.0 || angle > PI / 2.0) continue;

            if (ranges[i] > best_dist) {
                best_dist = ranges[i];
                best_index = i;
            }
        }
        return best_index;
    }

    // =========================================================================
    // Step 4 — Side / rear obstacle check
    // =========================================================================
    // When the car turns, its rear end swings outward. If something is very
    // close on the side we're turning toward (in the rear-facing quadrant),
    // we command straight-ahead instead to avoid clipping it.
    // This is a simple heuristic that works well for gradual obstacle layouts.
    bool rear_side_blocked(const std::vector<float>& ranges,
                           double angle_min,
                           double angle_increment,
                           double steering_angle)
    {
        // No turning → no rear swing risk
        if (std::abs(steering_angle) < 0.05) return false;

        bool turning_left = (steering_angle > 0);
        int n = static_cast<int>(ranges.size());

        for (int i = 0; i < n; i++) {
            double angle = angle_min + i * angle_increment;

            if (turning_left) {
                // Danger zone: left rear quarter (angles between +90° and +180°)
                if (angle > PI / 2.0 && angle < PI) {
                    if (ranges[i] > 0.0f && ranges[i] < static_cast<float>(safe_side_dist_)) {
                        return true;
                    }
                }
            } else {
                // Danger zone: right rear quarter (angles between -180° and -90°)
                if (angle < -PI / 2.0 && angle > -PI) {
                    if (ranges[i] > 0.0f && ranges[i] < static_cast<float>(safe_side_dist_)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // =========================================================================
    // Step 5 — Speed control based on forward clear distance
    // =========================================================================
    // Reads the mean LiDAR distance in a small window directly ahead of the
    // car (centred on 0°) and maps it linearly to a speed between min_speed_
    // and max_speed_. This has natural synergy with the disparity extender:
    // because the algorithm always tries to maximise forward distance, the car
    // is constantly working to re-establish the conditions for full speed.
    double compute_speed(const std::vector<float>& ranges,
                         double angle_min,
                         double angle_increment)
    {
        int n = static_cast<int>(ranges.size());

        // Index closest to 0° (directly ahead)
        int fwd_index = static_cast<int>(std::round(-angle_min / angle_increment));
        fwd_index = std::clamp(fwd_index, 0, n - 1);

        // Average a small window around dead-ahead to smooth out noise spikes
        const int window = 5;
        float sum = 0.0f;
        int count = 0;
        for (int i = fwd_index - window; i <= fwd_index + window; i++) {
            if (i >= 0 && i < n && ranges[i] > 0.0f) {
                sum += ranges[i];
                count++;
            }
        }
        float fwd_dist = (count > 0) ? sum / count : 0.0f;

        if (fwd_dist <= static_cast<float>(stop_dist_)) {
            return 0.0;
        } else if (fwd_dist >= static_cast<float>(full_speed_dist_)) {
            return max_speed_;
        } else {
            // Linear ramp between stop_dist and full_speed_dist
            // return min_speed_ + t * (max_speed_ - min_speed_);
            return min_speed_; // Keep simple speed for now
        }
    }

    // =========================================================================
    // Main LiDAR callback — orchestrates all steps
    // =========================================================================
    void lidar_callback(const sensor_msgs::msg::LaserScan::ConstSharedPtr scan_msg)
    {
        scan_count_++;

        // Emergency stop — publish zero speed and return immediately
        if (emergency_stop_) {
            auto msg = ackermann_msgs::msg::AckermannDriveStamped();
            msg.header.stamp       = this->now();
            msg.header.frame_id    = "base_link";
            msg.drive.speed        = 0.0;
            msg.drive.steering_angle = 0.0;
            drive_pub_->publish(msg);
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                                 "EMERGENCY STOP active — publishing zero speed.");
            return;
        }

        double angle_min       = scan_msg->angle_min;
        double angle_increment = scan_msg->angle_increment;
        const int n = static_cast<int>(scan_msg->ranges.size());

        if (n == 0) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                                 "Received empty /scan; skipping frame.");
            return;
        }

        // Step 1: Clean up raw scan data
        LidarPreprocessStats preprocess_stats;
        std::vector<float> preprocessed_ranges = preprocess_lidar(scan_msg->ranges, &preprocess_stats);

        auto pre_msg = sensor_msgs::msg::LaserScan(*scan_msg);
        pre_msg.ranges = preprocessed_ranges;
        preprocessed_pub_->publish(pre_msg);

        // Step 2: Extend every disparity to mask unsafe angles beside obstacles
        std::vector<float> ranges = preprocessed_ranges;
        DisparityStats disparity_stats;
        extend_disparities(ranges, angle_increment, &disparity_stats);

        // Publish extended ranges for visualization (e.g. Foxglove)
        auto disp_msg = sensor_msgs::msg::LaserScan(*scan_msg);
        disp_msg.ranges = ranges;
        disparities_pub_->publish(disp_msg);

        // Step 3: Find the farthest safely reachable point in the forward hemisphere
        int best_index = find_best_point(ranges, angle_min, angle_increment);

        const int fwd_idx = closest_index_to_zero_angle(angle_min, angle_increment, n);
        const float fwd_preprocessed = preprocessed_ranges[fwd_idx];

        // Guard: if no valid forward point exists, stop and wait
        if (best_index < 0) {
            RCLCPP_WARN(this->get_logger(), "No valid forward point found — stopping.");
            auto msg = ackermann_msgs::msg::AckermannDriveStamped();
            msg.header.stamp       = this->now();
            msg.header.frame_id    = "base_link";
            msg.drive.speed        = 0.0;
            msg.drive.steering_angle = 0.0;
            drive_pub_->publish(msg);
            return;
        }

        double target_angle = angle_min + best_index * angle_increment;
        const double raw_target_angle = target_angle;
        const float best_range = ranges[best_index];

        // Publish best point in the LiDAR frame for visualization/debugging.
        // This is the raw farthest-point decision before any rear-side override
        // or steering clamp.
        geometry_msgs::msg::PointStamped best_point_msg;
        best_point_msg.header.stamp = this->now();
        best_point_msg.header.frame_id = scan_msg->header.frame_id;
        best_point_msg.point.x = static_cast<double>(best_range) * std::cos(raw_target_angle);
        best_point_msg.point.y = static_cast<double>(best_range) * std::sin(raw_target_angle);
        best_point_msg.point.z = 0.0;
        best_point_pub_->publish(best_point_msg);

        visualization_msgs::msg::Marker marker_msg;
        marker_msg.header.stamp = best_point_msg.header.stamp;
        marker_msg.header.frame_id = best_point_msg.header.frame_id;
        marker_msg.ns = "gap_follow";
        marker_msg.id = 0;
        marker_msg.type = visualization_msgs::msg::Marker::SPHERE;
        marker_msg.action = visualization_msgs::msg::Marker::ADD;
        marker_msg.pose.position.x = best_point_msg.point.x;
        marker_msg.pose.position.y = best_point_msg.point.y;
        marker_msg.pose.position.z = 0.05;
        marker_msg.pose.orientation.x = 0.0;
        marker_msg.pose.orientation.y = 0.0;
        marker_msg.pose.orientation.z = 0.0;
        marker_msg.pose.orientation.w = 1.0;
        marker_msg.scale.x = 0.20;
        marker_msg.scale.y = 0.20;
        marker_msg.scale.z = 0.20;
        marker_msg.color.a = 1.0;
        marker_msg.color.r = 1.0;
        marker_msg.color.g = 0.2;
        marker_msg.color.b = 0.2;
        best_point_marker_pub_->publish(marker_msg);

        // Step 4: Override steering to straight if rear/side is about to be clipped
        bool rear_blocked = rear_side_blocked(ranges, angle_min, angle_increment, target_angle);
        rear_blocked = false;
        if (rear_blocked) {
            target_angle = 0.0;
        }

        // Hard-limit steering before publishing to reduce VESC clipping and
        // steering saturation oscillations.
        target_angle = std::clamp(target_angle, -max_steering_angle_, max_steering_angle_);

        // Step 5: Scale speed from PRE-EXTENSION forward clear distance.
        // Using post-extension ranges for speed can become overly conservative.
        double speed = compute_speed(preprocessed_ranges, angle_min, angle_increment);

        if (debug_enabled_ && (scan_count_ % static_cast<uint64_t>(debug_every_n_scans_) == 0)) {
            const double best_angle_deg = target_angle * 180.0 / PI;
            const double zero_ratio = static_cast<double>(preprocess_stats.num_zeros) /
                                      static_cast<double>(std::max(1, n));

            RCLCPP_INFO(
                this->get_logger(),
                "[dbg] scan=%lu pts=%d | preprocess: nan=%d +inf=%d -inf=%d neg=%d capped=%d zeros=%d(%.1f%%) | disparities=%d masked=%d max_mask=%d | best_idx=%d raw_angle=%.1fdeg final_angle=%.1fdeg rear_blocked=%s best_range=%.2fm fwd_pre=%.2fm speed=%.2f",
                scan_count_, n,
                preprocess_stats.num_nan,
                preprocess_stats.num_pos_inf,
                preprocess_stats.num_neg_inf,
                preprocess_stats.num_negative,
                preprocess_stats.num_capped,
                preprocess_stats.num_zeros,
                zero_ratio * 100.0,
                disparity_stats.num_disparities,
                disparity_stats.num_points_masked,
                disparity_stats.max_mask_width,
                best_index,
                raw_target_angle * 180.0 / PI,
                best_angle_deg,
                rear_blocked ? "true" : "false",
                best_range,
                fwd_preprocessed,
                speed);

            if (zero_ratio > 0.80) {
                RCLCPP_WARN(this->get_logger(),
                            "[dbg] High zero ratio (%.1f%%) in preprocessed scan. Check /scan frame/alignment and LiDAR driver output.",
                            zero_ratio * 100.0);
            }
        }

        // Step 6: Publish drive command
        auto drive_msg = ackermann_msgs::msg::AckermannDriveStamped();
        drive_msg.header.stamp       = scan_msg->header.stamp;
        drive_msg.header.frame_id    = "base_link";
        drive_msg.drive.steering_angle = target_angle;
        drive_msg.drive.speed          = speed;
        drive_pub_->publish(drive_msg);
    }
};

// =============================================================================
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<DisparityExtender>());
    rclcpp::shutdown();
    return 0;
}
